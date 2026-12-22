"""``osprey init`` — create the deployment repo.

This is the one way an OSPREY deployment comes into existence. It writes a git
repository that is the deployment: one directory, four zones.

    my-assistant/
    │  ═ SOURCE — tracked, user-edited ═══════════════
    ├── profile.yml  providers.yml  triggers.yml  README.md
    ├── facility/  web/  tiers/  apps/  .osprey/
    ├── agent/context/  agent/watchdogs/  agent/code_review/
    ├── agent/rules/  agent/mcp_servers/   (where the profile selects or the bundle ships them)
    ├── .gitignore  .env.example  .env.shared  ops/ci-extra.yml
    ├── .gitlab-ci.yml  ops/scripts/verify.sh   (with deploy coordinates)
    │  ═ SECRETS — ignored, durable ══════════════════
    ├── .env                       (seeded from the shell, when it has keys)
    │  ═ OUTPUT — ignored, disposable ════════════════
    ├── build/                     (absent until the first `osprey build`)
    │  ═ STATE — ignored, durable ════════════════════
    └── var/agent_data/

The source zone is materialized by the same machinery every other
materialization path uses (:func:`~.profile_cmd._materialize_profile_directory`,
in its repo-root layout). What this module adds is the repo around it: the
anchored four-zone ``.gitignore``, the README explaining the zones, the state
skeleton, the CI emission, and the initial commit.

Usage::

    osprey init                              # in-place, into an empty directory
    osprey init my-assistant --preset demo
    osprey init demo --preset demo --up -d --dev
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypeVar

import click

from osprey import repo_layout
from osprey.deployment.compose_merge import MERGED_COMPOSE_FILENAME
from osprey.upgrade.stamp import DEPLOYMENT_STAMP
from osprey.utils.workspace import (
    APPS_DIRNAME,
    LAYER_DIR_KINDS,
    PROFILE_FILENAME,
    STATE_ZONE_DIRS,
)
from osprey_connectors.dotenv import ENV_SHARED_FILENAME
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.logger import get_logger
from osprey_connectors.types import CLI_CONTROL_SYSTEM_TYPES, STANDIN

from . import output
from .profile_conventions import BUILD_OUTPUT_DIR, STATE_DIR, convention_for
from .repo_resolver import HELD_SOURCE_ZONE_DIRNAME
from .variant_selection import (
    VARIANT_DIRNAME,
    VARIANT_SETTING_FILENAME,
    VARIANT_SETTING_KEY,
)

if TYPE_CHECKING:
    # Annotation only — both modules are imported lazily inside the command
    # body to keep `osprey --help` off the build-profile import chain
    # (`test_importing_the_module_stays_off_the_heavy_chain` in
    # tests/cli/test_init_verb.py pins this).
    from osprey.deployment.reset import ForeignCheckoutError

    from .build_profile_schema import McpServerDef
    from .deploy_scaffold import ScaffoldedFile
    from .profile_cmd import _MaterializedProfile

logger = get_logger("init")

_V = TypeVar("_V")

#: Where the post-deploy health check lands in a four-zone repo. The source
#: zone IS the repo root here, so the check sits exactly where the pipeline
#: that invokes it says it does — there is no ``project/`` mirror in between.
REPO_VERIFY_PATH: tuple[str, ...] = tuple(
    repo_layout.child_display_path("scripts", "verify-script").split("/")
)

#: The STATE zone, created empty. Git-ignored, so deliberately WITHOUT a
#: ``.gitkeep``: a marker file there would be ignored too, and would be the one
#: thing ``osprey reset``'s wipe had to work around. A build recreates these
#: when they are absent, so a fresh clone and a reset repo look identical —
#: which is why the pair is imported rather than restated here.
_STATE_DIRS: tuple[str, ...] = STATE_ZONE_DIRS


# ---------------------------------------------------------------------------
# The files the repo owns, as opposed to the ones the profile owns
# ---------------------------------------------------------------------------


def _repo_gitignore() -> str:
    """The repo's ``.gitignore`` — one entry per generated or secret zone.

    Every zone entry is ANCHORED with a leading slash, which is the whole
    subtlety of the file: an unanchored ``build/`` or ``.env*`` also matches a
    same-named path anywhere deeper in the tree, including files moved there
    later, and it does it silently. The noise at the end is the deliberate
    exception, being a set of name patterns rather than paths: editor droppings
    and Python bytecode are junk wherever they land, and a seeded server package
    run in place lands them well below the root.
    """
    return f"""\
# This repo is the deployment: the source zone is tracked, and the
# generated or secret zones below never are. A fresh deployment has a clean
# `git status` from birth.

# OUTPUT — rendered by `osprey build` from the source zone. Regenerable in
# full, so it is never committed.
/{BUILD_OUTPUT_DIR}/

# STATE — the agent's memory, sessions, and audit log. Durable, host-local,
# and nobody else's business.
/{STATE_DIR}/

# The source zone `osprey init --force` is replacing, while the new one
# renders. A successful run removes it; one that is killed outright leaves it,
# and the next `osprey init` puts its contents back. Never committed either
# way — for the seconds it exists it is a second copy of files already tracked.
/{HELD_SOURCE_ZONE_DIRNAME}/

# APPLICATION VENDOR FILES — fetched by `osprey build` into each application's
# panel from its `vendor:` list. Build output inside the source zone.
/{APPS_DIRNAME}/*/panel/vendor/

# SECRETS — provider keys you set plus the tokens `osprey up` mints, and the
# lock file the write-back path creates beside them. Two exceptions carry no
# values a host may not share: .env.example, the documented variable list, and
# .env.shared, this deployment's committed defaults.
#
# Every zone entry above is anchored to the repo root with a leading slash. An
# unanchored `{BUILD_OUTPUT_DIR}/` or `.env*` would also swallow a same-named path anywhere
# deeper in the tree — including files moved there later — and it would do it
# silently.
#
# The same pattern covers `{VARIANT_SETTING_FILENAME}`, which is not a secret but is
# host-local for the same reason: it holds `{VARIANT_SETTING_KEY}=<name>`, naming
# which `{VARIANT_DIRNAME}/<name>.yml` overlay THIS host builds. Committing it would
# hand this host's choice to every other one.
/.env*
!/.env.example
!/{ENV_SHARED_FILENAME}

# The compose document a deploy merges here when the container runtime needs a
# single file. Machine-written, rewritten by every `osprey up`, removed by
# `osprey reset` — anchored for the same reason the zones above are.
/{MERGED_COMPOSE_FILENAME}

# OS / editor noise, and the bytecode Python leaves beside any server package
# run in place. Deliberately unanchored: these are junk at any depth.
.DS_Store
*.swp
*.swo
__pycache__/
*.py[co]
"""


def _repo_env_shared(
    name: str,
    _seeded: tuple[str, ...] = (),
    _facility_rule: bool = False,
    _absent: frozenset[str] = frozenset(),
) -> str:
    """The committed half of the deployment's environment, as a commented starter.

    Every line is commented out, because a deployment needs no shared defaults
    to run: the file exists so that the first setting every host at a site needs
    has an obvious home that is not each operator's own ``.env``. The proxy
    block is here rather than in ``.env.example`` for exactly that reason — it
    is a site fact, identical on every host, and it carries no secret.

    The header is the file's whole job. A reader arriving at two env files in
    one repo has one question, and it is answered in the first lines: this one
    is committed and shared, ``.env`` beside it is local and wins.
    """
    return f"""\
# {name} — shared, committed defaults.
#
# The non-secret half of this deployment's environment, and the one env file
# that IS tracked in git. Every host that clones this repo starts from the
# values here, so a setting the whole site needs — a proxy, a facility
# hostname, a shared port — belongs in this file rather than in each
# operator's own `.env`.
#
# Precedence, lowest first:
#
#   .env.shared   these defaults, committed, the same on every host
#   .env          this host's own values and every secret — LOCAL WINS
#
# A key set in both files takes its value from `.env`. There is nothing more to
# it than that: same syntax, same variables, lower precedence.
#
# One exception, and only if profile.yml asks for it: a variable listed under
# `env.pinned` is this file's to decide. `osprey up` refuses to start when
# `.env` or a shell export sets one.
#
# Never put a secret here — this file is committed. An API key, a token or a
# password goes in `.env`, which git ignores and which never leaves the host.
# Neither file ever enters a container image; both are read at run time.

# Proxy settings — uncomment if this site sits behind a corporate firewall.
# NO_PROXY=localhost,127.0.0.1
# HTTP_PROXY=http://proxy.example.com:8080
# HTTPS_PROXY=http://proxy.example.com:8080

# Site CA bundle — uncomment if a proxy re-signs TLS with a site CA.
# These reach the CONTAINERS that read this chain. The CA the IMAGES are built
# with, and the one the login service verifies the identity provider against,
# is `images.site_ca` under `config:` in profile.yml instead: it is baked into
# each image's trust store at build time rather than named as a path at run time.
# On RHEL-family hosts the system bundle lives here:
# SSL_CERT_FILE=/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
# REQUESTS_CA_BUNDLE=/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
# NODE_EXTRA_CA_CERTS=/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
"""


def _repo_readme(
    name: str,
    seeded: tuple[str, ...] = (),
    facility_rule: bool = False,
    absent: frozenset[str] = frozenset(),
) -> str:
    """The README an operator meets this layout through.

    Its subject is the repo, not the profile: which zone survives what, and the
    handful of commands the deployment is operated with. Everything specific to
    a single key lives in ``profile.yml``'s own comments, where the key is.
    """
    return f"""\
# {name}

This folder is your OSPREY assistant. Everything it is made of lives here. Its
name on this machine — the containers, volumes and images — is `project_name:`
in `profile.yml`, not the folder name.

## What is in here

| What | Where | In git? | Kept? |
| --- | --- | --- | --- |
| Your settings | {_settings_row(seeded, facility_rule, absent)} | yes | yes |
| Your API keys | `.env` | no | yes |
| Generated files | `{BUILD_OUTPUT_DIR}/` | no | no, safe to delete |
| The agent's memory and record | `{STATE_DIR}/agent_data/`, `{STATE_DIR}/agent_record/` | no | yes |

In full, the first row is: {_source_zone_prose(seeded, facility_rule, absent)}.

`{BUILD_OUTPUT_DIR}/` is generated from your settings every time you run `osprey build`.
Deleting it is always safe: no settings, no keys and no agent memory live there.

## The `.env` files

Two of these are yours to edit, one is documentation, and anything else
starting with `.env` is generated by a deploy — kept out of git, and never
edited by hand.

| File | What it is for | In git? |
| --- | --- | --- |
| `{ENV_SHARED_FILENAME}` | edit — the settings that are the same on every host | yes |
| `.env` | edit — this host's own values, and every key | no |
| `.env.example` | documentation — every variable this deployment reads | yes |
| `.env.merged` | generated — the settings a deploy hands the containers | no |

`{ENV_SHARED_FILENAME}` and `.env` are read together, `.env` last: if the same
setting appears in both, the one in `.env` wins. That is how a single host
changes a shared default without affecting anyone else. None of these files go
into a container image — they are all read when the deployment starts.

If `profile.yml` lists a variable under `env.pinned`, that one is the exception:
`{ENV_SHARED_FILENAME}` decides it, and `osprey up` refuses to start when `.env`
or a shell export disagrees.

`{MERGED_COMPOSE_FILENAME}` at the root is generated the same way, so a deploy
can hand the container runtime one file instead of several. It is kept out of
git, holds no keys, is rewritten by every `osprey up`, and `osprey reset`
removes it.

## Everyday commands

```bash
osprey build          # turn your settings into something runnable
osprey up -d          # start it in the background
osprey status         # what is running, and is it up to date
osprey logs           # watch the logs
osprey down           # stop it
```

Run these from anywhere inside this folder. They find their way to the top on
their own, so they need no arguments. `--repo PATH` points them somewhere else.

## Changing something

Edit `profile.yml` (or run `osprey set model=claude-sonnet-5` to change one setting),
then:

```bash
osprey build && osprey up -d
```

`osprey up` starts what `osprey build` last produced. If you change your
settings without rebuilding, `up` stops and tells you what changed, so a
half-finished edit cannot reach a running system. `osprey up --build` does both
steps; `osprey up --as-built` starts the previous build anyway.

## Running it on a server

To run this somewhere other than your own machine, fill in the `deploy:` section
at the end of `profile.yml` (which server, which CI system), then run:

```bash
osprey scaffold ci
```

That writes the pipeline files. Your own extra CI jobs go in `{repo_layout.display_path("ci-extra.yml")}`,
which nothing ever overwrites.

## Starting over

```bash
osprey reset          # stops everything, then deletes containers, agent data and {BUILD_OUTPUT_DIR}/
```

`reset` keeps the agent record and your API keys. `osprey reset --purge-audit`
deletes the record as well; that plus deleting this folder removes it all.

## Backups

Git covers your settings. `{STATE_DIR}/` and the root's `.env` files are everything
else — `.env`, and on a deployment with web terminals the deploy-written `.env.auth`,
which holds the password hashes and cannot be regenerated: without it `osprey up`
mints a new password for every user. A backup is a copy of those, and a restore is:

```bash
git clone <this repo> && tar xf state.tar.gz && osprey build && osprey up -d
```

## Common questions

### Adding an MCP server of your own

Put the server's Python package at `{repo_layout.entry("mcp_servers").path}/<name>/`. `osprey build` copies
it to `{BUILD_OUTPUT_DIR}/_mcp_servers/<name>/`, and an entry under `mcp_servers:`
in `profile.yml` says how to start it:

```yaml
mcp_servers:
  my_server:
    command: "{{current_python_env}}"
    args: [-m, my_server]
    env:
      PYTHONPATH: "{{project_root}}/{BUILD_OUTPUT_DIR}/_mcp_servers"
```

The hello-world preset ships `example_server` as a worked copy to read. Which
facility artifact kinds the gallery lists is a separate, top-level key, each
type conforming to one base form:

```yaml
artifact_server:
  extension_types:
    beam_study: {{label: Beam study, base_form: plots}}
```

### Adding a panel of your own

A panel is two halves, and one without the other is a tab that opens nothing.
The id goes in the `web_panels:` list, and its address goes under `config:`, as
the comment above `web_panels:` in `profile.yml` shows:

```yaml
web_panels:
  - elog

config:
  web.panels.elog.url: http://elog.example.org
  web.panels.elog.label: Elog
  web.panels.elog.path: /elog
```

### Mounting an extra directory into a web terminal

Deployments that give people their own web terminals mount per tier, in that
tier's file under `tiers/`. Each entry is a container volume string of two or
three non-empty parts, `source:target` or `source:target:mode`:

```yaml
# tiers/readwrite.yml
extra_mounts:
  - /opt/facility/data:/data:ro
```

Every key named here is written up in full at https://als-apg.github.io/osprey/.
"""


def _ci_extra_text(
    name: str,
    _seeded: tuple[str, ...] = (),
    _facility_rule: bool = False,
    _absent: frozenset[str] = frozenset(),
) -> str:
    """The starter ``ci-extra.yml`` — an include point with nothing in it yet.

    Written by this command and by nothing else, ever: the pipeline beside it
    is regenerated, and a facility needs one file in the CI surface that is
    safe to edit. The placeholder job exists because an empty file is not valid
    YAML for an ``include:`` to resolve.
    """
    return f"""\
# {name}'s own pipeline jobs.
#
# .gitlab-ci.yml is emitted by `osprey scaffold ci` and will be overwritten the
# next time it runs. This file never is — put anything facility-specific here:
# extra tests, an IOC smoke check, a notification hook. A job you add here runs
# beside the scaffolded ones; reusing a scaffolded job's name merges the two and
# the scaffolded pipeline's own keys win, so give a job of your own its own name.
#
# Example:
#
#   ioc-smoke-test:
#     stage: validate
#     image: python:3.12-slim
#     script:
#       - ./{repo_layout.display_path("scripts", "ioc_smoke_test.sh")}

# Placeholder so the include always parses. Delete it when you add a job.
.facility-jobs-go-here: {{}}
"""


# ---------------------------------------------------------------------------
# Where the repo goes, and whether it may go there
# ---------------------------------------------------------------------------


_IN_PLACE_NOT_EMPTY = (
    "Refusing to initialize in place: {target} is not empty.\n\n"
    "`osprey init` with no DIR writes the deployment into the current "
    "directory, which is the shape a freshly cloned empty repository has. "
    "Name a directory instead — `osprey init <name> --preset <NAME>` — or cd "
    "somewhere empty."
)

_NOT_A_DIRECTORY = "Not a directory: {target}. `osprey init` creates a deployment repo there."

# ---------------------------------------------------------------------------
# Every path `init` writes belongs to exactly one of four categories
# ---------------------------------------------------------------------------
#
# The categories are what make "--force is safe" checkable rather than asserted.
# Each one is a table that DRIVES the code path implementing it, so a file
# cannot be written by a path that no category names — which is exactly how the
# CI pair came to be regenerated by `--force` while the prose promised it was
# untouched. A file in no category is the bug; the test that enumerates a
# rendered repo against these tables is what catches it.
#
#   1. REPLACED   `profile_cmd.MATERIALIZED_SOURCE_ENTRIES` — the source zone.
#                 Drives `_replacing_source_zone`'s hold-aside and `_cleanup`'s
#                 rollback. The ONLY thing `--force` removes, and it removes it
#                 only once the replacement has been rendered and validated.
#   2. WRITE-ONCE :data:`WRITE_ONCE_FILES` below — the repo's own shell.
#                 Drives the write loop in `init`. Authored when absent, never
#                 rewritten, `--force` or not: from the moment they exist they
#                 are the facility's.
#   3. SCAFFOLDED :data:`CI_EMITTED_PATHS` below — the CI pair. Written by the
#                 scaffolding engine under its marker contract and never
#                 forced from here (see `_emit_ci`); regenerating an unmarked
#                 one is `osprey scaffold ci`'s job, with its own `--force`.
#   4. SEEDED     :data:`WRITE_ONCE_DIRS` below — directories copied out of the
#                 app bundle on a repo's FIRST-EVER materialization. Never
#                 replaced and never resurrected: `--force`/`--reset` neither
#                 touch them nor seed them again, so one the facility deleted
#                 stays deleted rather than reappearing under a later re-init.
#
# Nothing else in the repo is written by this command at all, so everything
# else — `.env`, `var/`, `build/`, `.git` — survives by construction rather
# than by a promise anybody has to maintain.


def _repo_gitignore_for(
    _name: str,
    _seeded: tuple[str, ...] = (),
    _facility_rule: bool = False,
    _absent: frozenset[str] = frozenset(),
) -> str:
    """:func:`_repo_gitignore`, with the uniform signature the table needs.

    The zone paths are the layout's, not the deployment's, so this is the one
    write-once file whose text varies with neither the name nor what was seeded
    — the bytecode patterns already cover a seeded server package wherever it
    put its ``__pycache__``.
    """
    return _repo_gitignore()


def _by_row(role: repo_layout.InitRole, by_key: Mapping[str, _V]) -> dict[str, _V]:
    """*by_key* re-keyed by the path of each row ``init`` treats as *role*, in table order.

    Raises:
        ValueError: A row of that role has no value, or a value names no such row.
    """
    rows = repo_layout.rows_with_init(role)
    if {row.key for row in rows} != set(by_key):
        raise ValueError(
            f"the {role} rows {[row.key for row in rows]} and their table {sorted(by_key)} differ"
        )
    return {row.path: by_key[row.key] for row in rows}


#: Files ``init`` authors and never rewrites — the write-once rows, each with the
#: builder producing its text. This mapping DRIVES the writing — ``init`` loops
#: over it rather than naming the files again — so a file that is written is a
#: file that is listed, and the ``--force`` promise below cannot describe a set
#: the code does not implement. Every builder takes the same four arguments —
#: the deployment's name, the directories :data:`WRITE_ONCE_DIRS` actually
#: seeded into this repo, whether the resolved profile selects the facility
#: rule, and the replaced entries and CI files the repo lacks
#: (:func:`_absent_entries`) — so that a builder may start describing any
#: conditional entry without the loop that calls it having to learn which
#: builders care.
WRITE_ONCE_FILES: Mapping[str, Callable[[str, tuple[str, ...], bool, frozenset[str]], str]]
WRITE_ONCE_FILES = _by_row(
    repo_layout.InitRole.WRITE_ONCE,
    {
        ".gitignore": _repo_gitignore_for,
        ENV_SHARED_FILENAME: _repo_env_shared,
        "README.md": _repo_readme,
        "ci-extra.yml": _ci_extra_text,
    },
)

#: Where the scaffolding engine puts the CI pair in a four-zone repo: the
#: scaffolded rows and the verifier inside ``scripts``. Read from the
#: declaration rather than imported because ``deploy_scaffold`` pulls the
#: build-profile chain in with it (TR-2); a test cross-checks these against the
#: engine's own ``CI_OUTPUT_NAMES`` and :data:`REPO_VERIFY_PATH` so the two
#: cannot drift.
CI_EMITTED_PATHS: tuple[str, ...] = (
    *repo_layout.paths(repo_layout.rows_with_init(repo_layout.InitRole.SCAFFOLDED)),
    repo_layout.child_display_path("scripts", "verify-script"),
)

#: The key of the convention row whose directory holds one Python MCP server's
#: package each. The seeding writes that directory and the pairing check reads
#: it, both at the row's path.
MCP_SERVER_SOURCE_DIR: str = repo_layout.entry("mcp_servers").key

#: Directories seeded out of the app bundle the first time a repo is
#: materialized, mapping the path each takes at the repo root to the
#: bundle-relative path it is copied from. An app bundle is laid out as a
#: deployment, so both are the seeded row's path. Once seeded they are the
#: facility's: nothing rewrites them, and nothing puts one back that the
#: facility removed. Like the tables above this one DRIVES its consumers — the
#: seeding, the ``--force`` promise, the README's zone row and the tests all
#: iterate it — so a second seeded row joins every one of them.
WRITE_ONCE_DIRS: Mapping[str, str] = {
    row.path: row.path for row in repo_layout.rows_with_init(repo_layout.InitRole.SEEDED)
}

#: The convention row holding the facility description a deployment rewrites in
#: its own words. Source zone, but in neither table above: it is not
#: materialized (a re-materialization must not replace the operator's own
#: facility text) and it is not seeded from the bundle (it is rendered from the
#: framework template, by `osprey init` and by the first build that finds it
#: missing).
(_FACILITY_RULE_ROW,) = repo_layout.rows_with_init(repo_layout.InitRole.FACILITY_RULE)

#: The key of :data:`_FACILITY_RULE_ROW`; its directory is the row's path.
FACILITY_RULE_DIR: str = _FACILITY_RULE_ROW.key

#: The durable content ``init`` never writes at all, and therefore never risks.
_UNTOUCHED_BY_INIT: tuple[str, ...] = tuple(
    repo_layout.listing_name(row)
    for row in repo_layout.rows_with_init(repo_layout.InitRole.UNTOUCHED)
)

#: Everything a re-materialization leaves intact — DERIVED from the categories
#: above rather than declared beside them. A new write-once file — or a new
#: seeded directory — appears here the moment it is added to the table that
#: writes it, which is the property a hand-maintained list cannot offer. The
#: seeded directories carry a trailing slash, both because that is what they
#: are and because the survival tests read the slash as "put a file inside it".
PRESERVED_BY_FORCE: tuple[str, ...] = (
    *_UNTOUCHED_BY_INIT,
    *WRITE_ONCE_FILES,
    *CI_EMITTED_PATHS,
    *(f"{name}/" for name in WRITE_ONCE_DIRS),
    repo_layout.listing_name(_FACILITY_RULE_ROW),
)

_PRESERVED_PROSE = ", ".join(PRESERVED_BY_FORCE)

# ---------------------------------------------------------------------------
# The texts that name the source zone, computed from the replaced rows
# ---------------------------------------------------------------------------

#: How init's texts word a replaced entry that is not plainly overwritten, by
#: row key: the provider catalog is merged (OSPREY's entries reset, the
#: operator's kept) and OSPREY's own record of the presets is rewritten, less
#: the files :data:`CARRIED_BY_FORCE` names. Every other replaced entry is
#: worded as replaced, losing any edit to it.
REPLACED_WORDING: Mapping[str, str] = {"providers.yml": "merged", ".osprey": "rewritten"}

if not set(REPLACED_WORDING) <= {
    row.key for row in repo_layout.rows_with_init(repo_layout.InitRole.REPLACED)
}:
    raise ValueError(f"{sorted(REPLACED_WORDING)} are not all entries init replaces")

#: The files inside a rewritten entry that a re-materialization carries across
#: byte for byte, by repo-relative POSIX path. The deployment stamp records the
#: format the repository is at and the OSPREY release its CI installs, and only
#: ``osprey upgrade`` moves either, so ``--force`` and ``--reset`` keep it as it
#: was, absent included.
CARRIED_BY_FORCE: tuple[str, ...] = (DEPLOYMENT_STAMP,)

if not all(
    any(
        carried.startswith(f"{repo_layout.entry(key).path}/")
        for key, wording in REPLACED_WORDING.items()
        if wording == "rewritten"
    )
    for carried in CARRIED_BY_FORCE
):
    raise ValueError(f"{list(CARRIED_BY_FORCE)} do not all lie inside a rewritten entry")


def _replaced_names(*wordings: str | None) -> list[str]:
    """The replaced entries worded as one of *wordings*, as a listing names them.

    ``None`` stands for an entry plainly replaced. Table order.
    """
    return [
        repo_layout.listing_name(row)
        for row in repo_layout.rows_with_init(repo_layout.InitRole.REPLACED)
        if REPLACED_WORDING.get(row.key) in wordings
    ]


def _and_list(names: list[str], *, serial_comma: bool) -> str:
    """*names* as an English list: ``a, b and c``, or ``a, b, and c`` with *serial_comma*."""
    if len(names) < 2:
        return "".join(names)
    return ", ".join(names[:-1]) + (", and " if serial_comma else " and ") + names[-1]


(_MERGED_ENTRY,) = _replaced_names("merged")


def _source_zone_names(
    replaced: list[str], seeded: tuple[str, ...], facility_rule: bool, absent: frozenset[str]
) -> list[str]:
    """*replaced* less *absent*, then what was seeded into THIS repo, then the facility rule's."""
    names = [*(name for name in replaced if name not in absent), *(f"{name}/" for name in seeded)]
    if facility_rule:
        names.append(repo_layout.listing_name(_FACILITY_RULE_ROW))
    return names


def _absent_entries(target: Path) -> frozenset[str]:
    """The replaced entries and CI files missing under *target*, as a listing names them.

    A preset materializes only the entries it ships, and the CI pair is emitted
    only where the profile says where to deploy, so what a repo has is read
    from the repo rather than from the tables.
    """
    candidates = [*_replaced_names(None, "merged", "rewritten"), *CI_EMITTED_PATHS]
    return frozenset(name for name in candidates if not (target / name.rstrip("/")).exists())


def _settings_row(
    seeded: tuple[str, ...] = (), facility_rule: bool = False, absent: frozenset[str] = frozenset()
) -> str:
    """The "Your settings" cell of the README's zone table.

    The source-zone entries the operator edits: every replaced one in the
    source zone except OSPREY's own record and what is *absent*, then what was
    seeded and the facility rule, under the same conditions as
    :func:`_source_zone_prose`.
    """
    replaced = [
        repo_layout.listing_name(row)
        for row in repo_layout.rows_with_init(repo_layout.InitRole.REPLACED)
        if row.zone is repo_layout.Zone.SOURCE and REPLACED_WORDING.get(row.key) != "rewritten"
    ]
    names = _source_zone_names(replaced, seeded, facility_rule, absent)
    return ", ".join(f"`{name}`" for name in names)


def _source_zone_prose(
    seeded: tuple[str, ...] = (), facility_rule: bool = False, absent: frozenset[str] = frozenset()
) -> str:
    """The SOURCE row of the README's zone table in full, derived from the categories above.

    The source zone is exactly what a materialization owns (the replaced rows),
    plus whatever :data:`WRITE_ONCE_DIRS` seeded into THIS repo, plus the
    facility rule, plus the repo shell ``init`` authors once
    (:data:`WRITE_ONCE_FILES`), plus the CI pair the scaffolding engine emits
    (:data:`CI_EMITTED_PATHS`) — the same derive-from-the-tables rule
    :data:`PRESERVED_BY_FORCE` follows, for the same reason: a zone named by hand
    drifts from the repo it describes.

    ``seeded`` is what this repo actually received, not the seeding table: an
    app template that ships no server package seeds nothing, and its README must
    not name a directory the operator will not find. The names arrive already
    filtered, so the row grows only where the directory does.

    ``facility_rule`` carries the same rule for the facility rule's directory,
    which is written only where the resolved profile selects the facility rule —
    the gate ``profile_cmd`` makes before it seeds the directory. A deployment
    whose rule selection leaves the facility rule out has no such directory, so
    its README does not name one.

    ``absent`` carries it for the replaced entries and the CI pair: the names
    :func:`_absent_entries` found missing under the target are left out.
    """
    replaced = _replaced_names(None, "merged", "rewritten")
    names = _source_zone_names(replaced, seeded, facility_rule, absent)
    names.extend(WRITE_ONCE_FILES)
    names.extend(name for name in CI_EMITTED_PATHS if name not in absent)
    return ", ".join(f"`{name}`" for name in names)


_ALREADY_A_REPO = (
    "{target} is already an OSPREY deployment repo (it has a profile.yml).\n\n"
    "Re-run with --force to re-materialize its source zone from the preset — "
    f"which replaces {_and_list(_replaced_names(None), serial_comma=False)}, "
    "losing any edit to them, and rewrites "
    f"{_and_list(_replaced_names('rewritten'), serial_comma=False)} except "
    f"{_and_list(list(CARRIED_BY_FORCE), serial_comma=False)}, which it keeps byte for byte. "
    f"In {_MERGED_ENTRY} the entries OSPREY ships are reset to the packaged values"
    " (your edits to them are lost) and the ones you added are kept. "
    "To start over on this name entirely, re-run with --reset: that re-materializes the "
    "source zone the same way AND destroys the previous deployment's "
    "containers, data volumes and images. These are left alone either way: "
    f"{_PRESERVED_PROSE}."
)

_FORCE_HELP = (
    "Re-materialize the source zone of an existing deployment repo, discarding edits to "
    f"{_and_list(_replaced_names(None), serial_comma=True)}, and rewriting "
    f"{_and_list(_replaced_names('rewritten'), serial_comma=True)} except "
    f"{_and_list(list(CARRIED_BY_FORCE), serial_comma=True)}, which it keeps byte for byte. "
    f"In {_MERGED_ENTRY} "
    "the entries OSPREY ships are reset to the packaged values (your edits to them are "
    f"lost) and the ones you added are kept. Never touches: {_PRESERVED_PROSE}."
)

_TARGET_NOT_EMPTY = (
    "{target} already exists, is not empty, and is not an OSPREY deployment "
    "repo.\n\n"
    "A deployment repo is one directory that holds nothing else, so this "
    "command will not write into a directory that is already someone's. "
    "Choose an empty or new path."
)

_NESTED_REPO = (
    "Refusing to create a deployment repo inside another one.\n\n"
    "{enclosing} is already an OSPREY deployment repo, and one repo is exactly "
    "one deployment — a nested one would be discovered by whichever profile.yml "
    "the command happened to reach first. For a variant, create a second repo "
    "beside this one from the same preset with different --set values."
)

#: Appended to :data:`_NESTED_REPO` when the enclosing repo has no profile.yml
#: at this instant because an interrupted ``--force`` left its source zone held
#: aside. Without it the refusal names a directory the operator can see is
#: missing its manifest, and reads as simply wrong.
_NESTED_HELD_ASIDE = (
    "Its profile.yml is not there to see right now: an `osprey init --force` "
    "was interrupted and its source zone is held aside inside that directory. "
    "Re-run that init to put it back — nothing has been lost."
)


def _resolve_target(directory: Path | None) -> Path:
    """The repo root this run writes, from the argument or from where we stand.

    With no DIR the deployment is written IN PLACE, into the working directory.
    That is the clone-your-empty-repository-first workflow: the operator made
    the repository on their forge, cloned it, and is standing in it. In-place
    therefore requires the directory to be empty apart from a ``.git`` — with a
    DIR the caller named a target, but without one they only named a location,
    and turning whatever they happened to be standing in into a deployment is
    not a thing to guess at.
    """
    if directory is not None:
        return Path(directory).resolve()

    here = Path.cwd().resolve()
    if any(entry.name != ".git" for entry in here.iterdir()):
        raise click.UsageError(_IN_PLACE_NOT_EMPTY.format(target=here))
    return here


def _refuse_without_a_container_runtime(target: Path, *, reset: bool, start: bool) -> None:
    """Refuse --reset or --up up front when no container runtime answers.

    Both flags need one for certain: ``--reset`` reads the containers and
    volumes the previous deployment owns in order to know what to remove, and
    ``--up`` starts them. Neither can be satisfied against a runtime that is
    not running, and both are known from the command line — so the check
    belongs here, with the other refusals, rather than after the repo has been
    written, git-initialized and committed. Asked later it is still correct and
    still refuses, but it refuses about a directory that now exists, and the
    operator's next move is deleting a repo they were never given a reason to
    want. Nothing this function refuses has created anything.

    The probe inside the reset itself stays where it is: a runtime can go down
    between here and there, and it is what proves an EMPTY listing means empty
    rather than unreachable. This one is about what gets written to disk.

    An ``init`` that neither resets nor starts anything writes files and stops,
    and is not asked — preparing a deployment repo on a machine with no
    container runtime is a thing people do.

    Raises:
        click.exceptions.Exit: With status 1, after printing the refusal.
    """
    if not (reset or start):
        return

    from osprey.deployment.reset import runtime_selection_config
    from osprey.deployment.runtime_helper import verify_runtime_is_running

    from .output import fail

    is_running, error = verify_runtime_is_running(runtime_selection_config(target))
    if is_running:
        return

    # The runtime messages are written as a headline and the steps that fix it,
    # which is `fail`'s summary and cause already -- so they are split rather
    # than reworded. Rewriting them here would mean maintaining a second copy of
    # every platform's remedy, and this is not the place that knows them.
    headline, _, detail = error.partition("\n")
    flags = " and ".join(flag for flag, given in (("--reset", reset), ("--up", start)) if given)
    # Named per flag rather than as one sentence about "the flags you gave":
    # what an operator has to decide is whether they still want the flag, and
    # that reads off the thing it was going to do.
    why = {
        "--reset": "--reset reads the containers and volumes the previous deployment "
        "left, to know what to remove.",
        "--up": "--up builds the deployment and starts its containers.",
        "--reset and --up": "--reset reads the containers and volumes the previous "
        "deployment left, to know what to remove, and --up then starts the new ones.",
    }[flags]
    cause = f"{why} Nothing was created."
    if detail.strip():
        cause += f"\n\n{detail.strip()}"

    # No remedy argument: the runtime messages ARE remedies -- numbered steps
    # for a daemon that is down, install links for one that is absent -- and
    # they are already in the cause. An arrow line restating "try again" would
    # be true for one of those cases and wrong for the other, which is worse
    # than leaving the arrow off.
    fail(headline, cause)
    raise click.exceptions.Exit(1)


def _refuse_enclosing_repo(target: Path) -> None:
    """Refuse a target that would nest one deployment repo inside another.

    Asked of the target's PARENT, not the target: a target that is itself
    already a repo is the ``--force`` re-materialization case, which
    :func:`_prepare_repo_root` answers, and reporting it as nesting would name
    the wrong problem. The walk starts at the nearest ancestor that exists,
    because ``osprey init a/b/c`` may name three directories at once.

    A parent whose source zone is HELD ASIDE is still a deployment repo, and
    nesting inside one is refused exactly as nesting inside a whole one is. It
    reaches this function as a failed lookup — there is no ``profile.yml`` up
    there for the moment — so the answer comes off
    :attr:`~.repo_resolver.RepoNotFoundError.held_aside` rather than from the
    return value. Letting it through would build a second deployment inside a
    facility's interrupted one, at the moment they are least able to see it.

    Raises:
        click.UsageError: When any ancestor holds a ``profile.yml``, or holds
            the source zone that one was replacing.
    """
    from .repo_resolver import RepoNotFoundError, find_repo_root

    start = target.parent
    while not start.is_dir() and start != start.parent:
        start = start.parent

    try:
        enclosing = find_repo_root(start)
    except RepoNotFoundError as e:
        if e.held_aside is None:
            # The happy path: nothing above us is a deployment.
            return
        raise click.UsageError(
            _NESTED_REPO.format(enclosing=e.held_aside) + f"\n\n{_NESTED_HELD_ASIDE}"
        ) from e
    raise click.UsageError(_NESTED_REPO.format(enclosing=enclosing))


def _prepare_repo_root(target: Path, *, force: bool) -> bool:
    """Settle whether the source zone may be written into ``target``.

    Four cases, and none of them writes or removes anything: the target does not
    exist (the materializer creates it); it exists and is empty apart from a
    ``.git`` (an empty clone, or the operator's own ``mkdir``); it exists and is
    already a deployment repo (``--force`` re-materializes it); or it exists
    and is something else, which is refused.

    Deciding is ALL this does. What ``--force`` replaces is
    :data:`~.profile_cmd.MATERIALIZED_SOURCE_ENTRIES`, and the replacement is
    :func:`_replacing_source_zone`'s to carry out, at the point where a
    replacement exists to put there. The repo's ``.git``, its ``var/`` state,
    and its CI files are outside that set entirely, and its ``.env`` is only
    ever appended to — a key already on file keeps its value, whatever the
    shell exports. So re-running this command over a live deployment can never
    cost a secret or an agent's memory.

    Returns:
        Whether this run is creating the directory, so a failure can undo it.

    Raises:
        click.UsageError: When the target must not be written into.
    """
    if not target.exists():
        return True
    if not target.is_dir():
        raise click.UsageError(_NOT_A_DIRECTORY.format(target=target))

    if not any(entry.name != ".git" for entry in target.iterdir()):
        return False

    if not (target / PROFILE_FILENAME).is_file():
        raise click.UsageError(_TARGET_NOT_EMPTY.format(target=target))
    if not force:
        raise click.UsageError(_ALREADY_A_REPO.format(target=target))
    return False


def _reinstate_held_source_zone(target: Path) -> None:
    """Put back a source zone a killed ``--force`` run left held aside.

    :func:`_replacing_source_zone` restores what it moved on every exception,
    Ctrl-C included. It cannot restore anything if the process is killed
    outright, and the holding directory
    (:data:`~.repo_resolver.HELD_SOURCE_ZONE_DIRNAME`) exists for as long as a
    materialization takes — so what that leaves is a repo whose source zone is
    intact but one directory down, where nothing can find it: the marker every
    verb discovers a repo by is in the holding directory too.

    This is the only code that puts it back. Every other verb reaches
    :func:`~.repo_resolver.find_repo_root`, which recognizes the same holding
    directory and says what happened — but recognizing is all it does, because a
    read path that repaired the repo underneath ``osprey status`` would be a
    surprise nobody asked for. It names this command as the repair instead.

    Mirrors :func:`~.build_cmd._repair_interrupted_swap`, which answers the same
    question for the render's staging directory.

    THE HELD COPY WINS. An entry standing in the repo AND held aside is a
    killed run's half-written output sitting where the facility's own zone
    belongs, so the output is removed and the held entry moves back over it.
    The rule is worth stating as a rule, because the tempting answer is the
    wrong one: when two copies of a zone exist, keep the one nothing can
    regenerate. Re-running the command reproduces the output; nothing
    reproduces a facility's edits.

    Only the names in :data:`~.profile_cmd.MATERIALIZED_SOURCE_ENTRIES` are
    reinstated — an unrecognized name is not something to move into a repo
    root sight unseen. Neither is it something to delete: the way one gets
    there is a crash under an osprey whose source zone included an entry this
    version has since renamed, which makes it a facility's file that this
    version simply has no place for. So the holding directory is removed only
    when the restore emptied it, and otherwise stays, named, for its owner to
    decide about. It is git-ignored, so leaving it costs nothing.

    Clearing what stands in a held entry's way is
    :func:`~.build_cmd._clear_leftover`'s job, for the same reason the swap
    hands it the same job: every removal here is followed by a rename onto the
    name that was removed, so a half-written output nobody can delete — a
    container's root-owned files, an NFS sillyrename — must be moved out of the
    way instead of silently left to fail that rename. Failing to put a source
    zone back is the one outcome this function must never reach quietly.
    """
    from osprey.utils.workspace import STATE_DIR_NAME

    from .build_cmd import _clear_leftover
    from .profile_cmd import MATERIALIZED_SOURCE_ENTRIES

    stash = target / HELD_SOURCE_ZONE_DIRNAME
    if not stash.is_dir():
        return

    # The STATE zone, for the same reasons the swap parks there: git-ignored,
    # same filesystem, and not part of what a re-materialization replaces.
    aside_root = target / STATE_DIR_NAME
    for name in MATERIALIZED_SOURCE_ENTRIES:
        held = stash / name
        if not held.exists():
            continue
        destination = target / name
        _clear_leftover(destination, aside_root=aside_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        held.rename(destination)
        # A nested entry was held under its group directory; once the entry is
        # back, that group is an empty directory nobody can name as leftover.
        _prune_emptied_groups(stash, name)

    unrecognized = sorted(entry.name for entry in stash.iterdir())
    if unrecognized:
        output.warn(
            f"Put your files back from {stash}, but left {', '.join(unrecognized)} in it",
            "This version of osprey has no place for anything by those names, "
            "and nothing will read them. Move them out, or delete that "
            "directory yourself.",
        )
        return
    # Not best-effort either: while this directory stands, every verb finds the
    # repo through it and refuses (:func:`~.repo_resolver.find_repo_root`), so a
    # stash that survives its own emptying leaves the repo exactly as unusable
    # as the crash did.
    _clear_leftover(stash, aside_root=aside_root)


@contextmanager
def _replacing_source_zone(target: Path, *, active: bool) -> Iterator[None]:
    """Hold the existing source zone aside for the duration of the block.

    ``--force`` replaces the source zone, and the replacement only comes into
    existence INSIDE this block: the preset resolves there, the ``--set``
    edits apply there, the layers are emitted there, and the profile
    that was written is validated there — the last of those after files are on
    disk. So the old zone is moved rather than removed. The block returns and
    the holding directory goes; it raises and every entry goes back exactly as
    it was, byte for byte.

    Delete-first could not offer that at any ordering. There is no point in the
    sequence where every way the materialization can fail is already behind it,
    so a mistyped preset would cost a facility its edited ``profile.yml``: the
    clearing has to run somewhere, and everything that validates the operator's
    input runs after it.

    Only the entries in :data:`~.profile_cmd.MATERIALIZED_SOURCE_ENTRIES` move.
    Everything else in the repo — :data:`PRESERVED_BY_FORCE` — this command
    either never writes at all or, in the single case of ``.env``, only ever
    appends to: the materialization adds provider keys the shell exports and
    that the file does not already carry, and never rewrites a value that is
    already there. So no edit of an operator's is at stake in any of it, and
    none of it is this context manager's to hold aside.

    Args:
        target: The repo root whose source zone is being replaced.
        active: Whether this run replaces anything, i.e. ``--force`` over an
            existing repo. False makes the block a plain pass-through: a fresh
            materialization has nothing to hold aside.

    Raises:
        click.ClickException: When the holding directory's own path is occupied
            by something this command cannot clear. Raised before a single
            entry moves, so the repo is exactly as it was.
    """
    from .profile_cmd import MATERIALIZED_SOURCE_ENTRIES

    if not active:
        yield
        return

    # BEFORE the survey, not after: reinstating a killed run's zone puts entries
    # back into the repo, and those entries are precisely the ones this run has
    # to hold aside. Surveying first would leave a facility's restored zone
    # standing where the new one is about to be written.
    _reinstate_held_source_zone(target)

    present = [name for name in MATERIALIZED_SOURCE_ENTRIES if (target / name).exists()]
    if not present:
        yield
        return

    stash = target / HELD_SOURCE_ZONE_DIRNAME
    try:
        stash.mkdir()
    except FileExistsError as e:
        # Only reachable when the reinstate above could not clear the path — it
        # is a file, or its removal failed. Refusing here costs the operator a
        # re-run; moving the zone into a directory whose contents are unknown
        # could cost them the zone, because a rename onto an existing file
        # replaces it silently.
        raise click.ClickException(
            f"{stash} is in the way: `osprey init --force` needs that path to "
            f"hold your current source zone while the new one renders, and "
            f"something is already there. If it is what an interrupted run left, "
            f"its contents are yours — move them somewhere you can read them, "
            f"then re-run."
        ) from e

    # Inside the guard, not before it: a move that fails part-way has already
    # held some entries aside, and those go back like any other failure's.
    moved: list[str] = []
    try:
        for name in present:
            held = stash / name
            held.parent.mkdir(parents=True, exist_ok=True)
            (target / name).rename(held)
            moved.append(name)
        yield
        # Inside the guard: a carry that fails puts the whole zone back, so the
        # stamp is never lost with the holding directory.
        _carry_held_files(stash, target)
    except BaseException:
        for name in moved:
            # The materializer removes what it wrote before it raises, but it
            # does so best-effort — anything it could not remove is in the way
            # of the entry that has to go back.
            written = target / name
            if written.is_dir():
                shutil.rmtree(written, ignore_errors=True)
            else:
                written.unlink(missing_ok=True)
            written.parent.mkdir(parents=True, exist_ok=True)
            (stash / name).rename(written)
        shutil.rmtree(stash, ignore_errors=True)
        raise

    # A nested entry the new zone did not bring back leaves its group directory
    # standing empty in the repo; a group is only ever there to hold entries.
    for name in present:
        _prune_emptied_groups(target, name)

    # The replacement is complete, so a holding directory that will not go is
    # not worth failing over — it is a stale copy of files that are all present
    # and correct. It IS worth saying out loud: `.gitignore` covers it in a repo
    # this command wrote, but the file is write-once, so a repo created before
    # this entry existed would sweep it into the next `git add --all`.
    shutil.rmtree(stash, ignore_errors=True)
    if stash.exists():
        output.warn(
            f"Could not remove {stash}",
            "It holds the files that were just replaced, so everything in it "
            "is an older copy of what is now in the repo. Remove it before "
            "you commit.",
        )


def _carry_held_files(stash: Path, target: Path) -> None:
    """Put each :data:`CARRIED_BY_FORCE` file held in *stash* back into *target*, unchanged.

    The bytes are copied as they are, never re-stamped or raised. A file the
    held zone did not hold stays absent.
    """
    for rel in CARRIED_BY_FORCE:
        held = stash.joinpath(*rel.split("/"))
        if not held.is_file():
            continue
        kept = target.joinpath(*rel.split("/"))
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(held.read_bytes())


def _stamp_written_repo(target: Path, *, first_ever: bool) -> list[str]:
    """Stamp the rows of the repository init just wrote; the lines to print about it.

    A first init stamps the deployment row at the format this release reaches
    and records the release CI installs. A re-materialization stamps no
    deployment row: :func:`_replacing_source_zone` carried the old stamp across
    unchanged, and only ``osprey upgrade`` raises it. Either way the facility
    row is stamped for a single ``facility/`` tree holding machine facts,
    because init just copied that tree from this release's bundle; a tree the
    profile mounts from a machine repository is not init's to stamp.

    The lines say what CI installs when that differs from the running build:
    on a first init by a build that is not a release, and on a
    re-materialization whose stamp records another release than this one.

    Raises:
        click.ClickException: When a stamp cannot be written; the message is
            the stamp writer's repair sentence.
    """
    from osprey.repo_retired import profile_facility_roots
    from osprey.upgrade import stamp
    from osprey_facility.format_stamp import (
        StampWriteError,
        current_facility_format,
        write_facility_stamp,
    )
    from osprey_facility.roots import FacilityRoots, holds_machine_facts

    from .upgrade_cmd import ci_release_line

    lines: list[str] = []
    try:
        if first_ever:
            recorded = stamp.write_deployment_stamp(target, stamp.current_deployment_format())
            if recorded.unreleased_reason is not None:
                lines.append(ci_release_line(recorded))
        else:
            running = stamp.get_release_version() if stamp.is_release() else None
            kept = stamp.read_deployment_stamp(target).release
            if running is not None and kept != running:
                lines.append(
                    f"CI keeps installing {kept} until `osprey upgrade` records {running}."
                    if kept is not None
                    else f"{DEPLOYMENT_STAMP} records no OSPREY release, so CI fails "
                    f"until `osprey upgrade` records {running}."
                )
        roots = profile_facility_roots(target)
        if (
            isinstance(roots, FacilityRoots)
            and not roots.mounted
            and holds_machine_facts(roots.content)
        ):
            write_facility_stamp(roots.content, current_facility_format())
    except StampWriteError as exc:
        raise click.ClickException(str(exc)) from exc
    return lines


def _prune_emptied_groups(root: Path, name: str) -> None:
    """Remove the directories between *root* and the entry *name* that are empty.

    A nested entry (``agent/rules``) lives inside a group directory that exists
    only to hold entries, so once the entry has moved out the group is removed
    if nothing else is in it — deepest first, and never *root* itself.

    Args:
        root: The directory *name* is relative to.
        name: A root-relative POSIX path, as a row declares it.
    """
    for group in PurePosixPath(name).parents:
        if group == PurePosixPath("."):
            return
        try:
            (root / group).rmdir()
        except FileNotFoundError:
            continue
        except OSError:
            # Not empty, or not a directory: either way the groups above it
            # hold something too.
            return


def _discard_created_root(target: Path, *, created: bool) -> None:
    """Undo the directory this run created, when nothing was left in it.

    Without this a failed run leaves an empty directory behind that the next
    attempt then refuses — the caller having done nothing wrong twice.
    """
    if not created or not target.is_dir():
        return
    try:
        if not any(target.iterdir()):
            target.rmdir()
    except OSError:
        # Cleanup must never mask the failure that brought us here.
        pass


# ---------------------------------------------------------------------------
# git
# ---------------------------------------------------------------------------


def _enclosing_git_dir(target: Path) -> Path | None:
    """The git repository already covering ``target``, if there is one.

    Includes ``target`` itself: the clone-first workflow puts the deployment
    inside a repository that exists precisely to hold it.
    """
    for candidate in (target, *target.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _bootstrap_git(target: Path, *, no_git: bool) -> str:
    """``git init`` plus an initial commit, and say what happened either way.

    A deployment repo is a repository: the pipeline resolves its ``include:``
    through git, the deploy host gets its copy by cloning, and the source zone
    is the record of what the deployment IS. Committing it here means the
    operator's first ``git status`` is clean, which is the property the
    four-zone ``.gitignore`` exists to give them.

    Nothing is done when a repository already encloses the target. Two
    different situations reach that branch and both want the same answer:
    an empty clone, where the operator will review and commit themselves; and
    an ``osprey init`` run inside some unrelated checkout, where committing
    would add a deployment to somebody else's history.

    Every failure degrades to a note. No git on PATH, a git that errors, no
    configured commit identity — the repo is complete without any of it, so
    none is worth failing the command over.

    Returns:
        One line for the summary.
    """
    if no_git:
        return "Skipped `git init` (--no-git). Run it yourself to keep this in version control."

    enclosing = _enclosing_git_dir(target)
    if enclosing is not None:
        where = "here" if enclosing == target else f"at {enclosing}"
        return (
            f"Found a git repository already {where}, and left it alone. Commit when you are ready."
        )

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=target, capture_output=True, text=True, timeout=30
        )

    steps = (
        ("init", "--quiet", "--initial-branch", "main"),
        ("add", "--all"),
        ("commit", "--quiet", "-m", "Initial deployment"),
    )
    try:
        for step in steps:
            completed = run(*step)
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout).strip().splitlines()
                logger.warning(
                    "`git %s` failed in %s: %s", step[0], target, detail[-1] if detail else ""
                )
                return (
                    f"`git {step[0]}` failed. Everything was created, but nothing is committed yet."
                )
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("Could not run git in %s: %s", target, e)
        return "No git found, so `git init` was skipped. Run it yourself to keep this in\n  version control."

    return "Started a git repo and made the first commit."


# ---------------------------------------------------------------------------
# --up
# ---------------------------------------------------------------------------


def _chain_up(ctx: click.Context, target: Path, *, detached: bool, dev: bool) -> None:
    """Render the deployment and start it, as ``--up`` promises.

    Both verbs are looked up on the root group rather than imported, so this
    stays one call into the same commands an operator would type — there is no
    second code path that starts a deployment.

    Raises:
        click.ClickException: When either verb is unavailable, or when a flag
            this command accepted has nowhere to go. Both are framework
            problems rather than operator mistakes, so they are named as such
            instead of being dropped in silence.
    """
    import os

    group = ctx.find_root().command
    verbs: dict[str, click.Command | None] = (
        {name: group.get_command(ctx, name) for name in ("build", "up")}
        if isinstance(group, click.Group)
        else {"build": None, "up": None}
    )
    missing = sorted(name for name, command in verbs.items() if command is None)
    if missing:
        raise click.ClickException(
            f"--up cannot run: `osprey {'` and `osprey '.join(missing)}` "
            f"{'is' if len(missing) == 1 else 'are'} not available in this "
            f"installation. The deployment repo was created — build and start "
            f"it once the verb lands."
        )

    build_cmd = verbs["build"]
    up_cmd = verbs["up"]
    assert build_cmd is not None and up_cmd is not None  # guarded by `missing` above
    # Both verbs discover their repo by walking up from the working directory,
    # so standing in it is what makes the chain act on the repo just created.
    # `--repo` is passed as well where the verb declares it, which makes the
    # chained call the same call an operator would type.
    previous = Path.cwd()
    os.chdir(target)
    try:
        ctx.invoke(build_cmd, **_forwarded(build_cmd, target, {"dev": dev}))
        ctx.invoke(up_cmd, **_forwarded(up_cmd, target, {"detached": detached, "dev": dev}))
    finally:
        os.chdir(previous)


def _forwarded(command: click.Command, target: Path, flags: dict[str, bool]) -> dict[str, object]:
    """The keyword arguments to invoke ``command`` with, for the ``--up`` chain.

    A verb that declares no ``--repo`` is fine — the chain runs from inside the
    repo either way. A verb that declares no home for a flag in ``flags`` is
    NOT, and that is judged on the NAME alone, whether or not the operator set
    it. A guard that only fired on a flag someone happened to pass would go
    quiet exactly when it mattered least — the first run after ``up`` renamed
    ``--dev`` — and then, months later, silently start a deployment in the
    wrong mode for whoever finally passed it. In a control-system CLI a
    renamed flag should break the chain loudly, at the first test that runs it.

    Raises:
        click.ClickException: When a flag this chain forwards has nowhere to go.
    """
    declared = {param.name for param in command.params}
    homeless = sorted(name for name in flags if name not in declared)
    if homeless:
        raise click.ClickException(
            f"--up cannot forward {', '.join(homeless)} to `osprey {command.name}`: "
            f"it declares no such option."
        )

    kwargs: dict[str, object] = {name: value for name, value in flags.items() if name in declared}
    if "repo" in declared:
        kwargs["repo"] = target
    return kwargs


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------


def _list_presets_callback(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
    """Eager --list-presets: print the bundled presets and exit before anything parses.

    The list itself is ``osprey profile presets``'s
    (:func:`~.profile_cmd.echo_preset_names`) — same question, so same answer and
    one writer of it. Only the eagerness is this flag's own.
    """
    if not value or ctx.resilient_parsing:
        return
    from .profile_cmd import echo_preset_names

    echo_preset_names()
    ctx.exit(0)


def _point_at_set(ctx: click.Context, param: click.Parameter, value: str | None) -> None:
    """Answer a profile shorthand typed as a flag with the spelling that works.

    ``--provider cborg`` is the natural guess and is not an option: the
    shorthands are values written into the emitted profile, so they are spelled
    ``--set provider=cborg``. Click answers an unknown option with the nearest
    one it has by edit distance — a suggestion that would not have worked
    either, so the first thing an operator met was a second wrong spelling.

    Registered as hidden options rather than checked after parsing, because
    Click rejects an unknown option before any callback of ours runs.

    Raises:
        click.UsageError: Whenever the flag was given at all.
    """
    if value is None or ctx.resilient_parsing:
        return
    raise click.UsageError(
        f"There is no --{param.name.replace('_', '-')} option. {param.name} is a "
        f"profile setting, so it is baked in with --set: --set {param.name}={value}"
    )


#: The ``--set`` shorthand keys that get typed as flags, and are refused as
#: flags with the spelling that works. Spelled out rather than imported from
#: :data:`~.build_profile_resolve.SHORTHAND_OVERRIDE_KEYS`, which is where they
#: are defined: options are declared at decoration time, so importing them
#: there would put the whole build-profile chain on this module's import — the
#: one thing ``test_importing_the_module_stays_off_the_heavy_chain`` exists to
#: prevent. The copy is held to the original by
#: ``test_the_refused_flags_are_the_documented_shorthands``, so a shorthand
#: added there and not here fails a test rather than going quietly uncaught.
_SHORTHAND_FLAG_KEYS = ("provider", "model", "channel_finder_mode", "connector", "port_base")


def _reject_shorthand_flags(command: Callable) -> Callable:
    """Add one hidden, always-refusing option per ``--set`` shorthand key."""
    for key in _SHORTHAND_FLAG_KEYS:
        command = click.option(
            f"--{key.replace('_', '-')}",
            key,
            hidden=True,
            expose_value=False,
            metavar="VALUE",
            callback=_point_at_set,
        )(command)
    return command


@click.command()
@click.argument("directory", required=False, type=click.Path(path_type=Path))
@click.option(
    "--preset",
    default=None,
    metavar="NAME",
    help="Bundled preset to materialize (see --list-presets).",
)
@click.option(
    "--set",
    "set_pairs",
    multiple=True,
    metavar="KEY.PATH=VALUE",
    help="Inline scalar/list override baked into the emitted profile (repeatable). "
    "RHS parsed as YAML. Top-level shorthands: provider, model, "
    "channel_finder_mode, connector (the control system to talk to — "
    f"{', '.join(CLI_CONTROL_SYSTEM_TYPES)}; a deployment being pointed at "
    f"its stand-in may also set {STANDIN}), port_base (move the whole "
    "deployment off the default 10000 port block, e.g. --set port_base=42000).",
)
@click.option(
    "--list-presets",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=_list_presets_callback,
    help="List bundled preset names and exit.",
)
@click.option(
    "--force",
    is_flag=True,
    help=_FORCE_HELP,
)
@click.option(
    "--no-git",
    "no_git",
    is_flag=True,
    help="Skip `git init` and the initial commit.",
)
@click.option(
    "--reset",
    "reset",
    is_flag=True,
    help="Start over on this name: destroy the containers, data volumes and "
    "images left by a previous deployment of it, and re-materialize the source "
    "zone as --force does when the repo directory still exists. Removing a "
    "deployment's directory never removed its runtime state — it is keyed on "
    "the project_name (proposed from the folder name and recorded in "
    "profile.yml) and outlives the directory — so re-creating under a used "
    f"name inherits its stores. Discards their data. Never touches: {_PRESERVED_PROSE}.",
)
@click.option(
    "--revalidate",
    is_flag=True,
    help="Bring an existing deployment repo to this OSPREY in place — the current "
    "profile vocabulary, what its presets changed since the repo last took them "
    "(applied only where you kept the preset's value; your edits are left alone), "
    "the provider entries OSPREY added since (your values are kept), its "
    "own skills/agents/rules/output styles/hooks "
    "named where they render today — and print the diff. Only on a repo that holds "
    "profile.yml; with --preset, switches to that preset and fills from it; not with "
    "--force or --reset.",
)
@click.option("--up", "start", is_flag=True, help="Build the deployment and start it.")
@click.option("-d", "--detach", "detached", is_flag=True, help="With --up: run in the background.")
@click.option("--dev", is_flag=True, help="With --up: start in development mode.")
@_reject_shorthand_flags
@click.pass_context
def init(
    ctx: click.Context,
    directory: Path | None,
    preset: str | None,
    set_pairs: tuple[str, ...],
    force: bool,
    no_git: bool,
    reset: bool,
    revalidate: bool,
    start: bool,
    detached: bool,
    dev: bool,
) -> None:
    """Create a deployment repo from a preset.

    DIRECTORY is the repository the deployment lives in. Its folder name is
    proposed as project_name and recorded in profile.yml, and every container,
    volume and image of the deployment is named from that. Omit it to initialize the current directory in place,
    which is how a repository cloned empty from a forge is filled in.

    The repo holds four zones — source you edit, secrets, disposable build
    output, and durable state:

    \b
      profile.yml     the manifest; everything the preset configures, explicit
      facility/ web/ tiers/ apps/ triggers.yml  the material it names — yours to edit
      .env            provider keys, seeded from your shell where it has them
      build/          rendered by `osprey build`; gitignored, 100% disposable
      var/            agent memory and audit log; gitignored, durable

    `git init` and an initial commit run at the end, unless a git repository
    already encloses the target or --no-git is given.

    Examples:

    \b
      $ osprey init --list-presets
      $ osprey init my-assistant --preset demo
      $ osprey init demo --preset demo --up -d --dev
      $ osprey init my-assistant --revalidate
    """
    if revalidate:
        _revalidate(
            directory,
            preset=preset,
            conflicts={
                "--force": force,
                "--reset": reset,
                "--set": bool(set_pairs),
                "--up": start,
                "-d/--detach": detached,
                "--dev": dev,
                "--no-git": no_git,
            },
        )
        return
    if preset is None:
        raise click.UsageError(
            "Missing --preset. A deployment starts from a bundled preset — run "
            "`osprey init --list-presets` to see them."
        )
    from .build_profile_presets import layer_preset_refusal

    layer_refusal = layer_preset_refusal(preset)
    if layer_refusal is not None:
        raise click.UsageError(layer_refusal)
    if (detached or dev) and not start:
        raise click.UsageError(
            "-d/--dev only mean something with --up, which is what starts the deployment."
        )

    from .main import lifecycle_reporter
    from .profile_cmd import _directory_derived_name, _materialize_profile_directory
    from .summary_card import print_summary_card

    target = _resolve_target(directory)
    _refuse_enclosing_repo(target)
    # Before `_prepare_repo_root` below writes anything: --reset and --up are
    # both preconditions on a running container runtime, and a run that cannot
    # honor them should not leave a repo behind to be cleaned up by hand.
    _refuse_without_a_container_runtime(target, reset=reset, start=start)
    # Before anything is decided: a repo whose last `--force` run was killed
    # mid-replacement is a whole repo again, so the refusals below judge the
    # deployment the operator has rather than the wreck of one.
    _reinstate_held_source_zone(target)
    # A run that replaces an existing deployment's source zone (`--force`, and
    # `--reset`, which implies its file half) judges that deployment first: one
    # holding anything at a retired path stops before the zone is held aside,
    # so its operator content is never replaced from an unmigrated layout.
    if (force or reset) and (target / PROFILE_FILENAME).is_file():
        from osprey.repo_retired import refuse_retired_layout

        refuse_retired_layout(target)
    # Write-once is a promise about the REPO, not about one materialization, so
    # the question has to be asked here — before `_replacing_source_zone` moves
    # profile.yml aside. Inside the materializer a `--force` or `--reset` run
    # always looks like a first init, and would re-seed a directory the operator
    # deliberately deleted.
    first_ever = not (target / PROFILE_FILENAME).is_file()
    # `--reset` implies `--force`'s file half. Its promise is "start over on
    # this name", and a source zone left standing from the last deployment is
    # not a start over — an edited profile.yml or a file an older preset wrote
    # would carry into the new deployment silently. It is also what lets the
    # flag work at all on the case it exists for: without it, a used name is
    # refused right here, before the reset it asked for could ever run.
    replacing = force or reset
    created = _prepare_repo_root(target, force=replacing)

    # The reporter is installed around the `--up` chain as well as around the
    # creation itself: `_chain_up` invokes `build` and `up`, each of which finds
    # this one already installed and reports into it, so `init --up` reads as
    # one run of phases rather than three commands' worth.
    with lifecycle_reporter() as reporter:
        # The phase opens only once the refusals above are past, so a run that
        # is turned away prints its reason and nothing else.
        with reporter.phase(f"Creating {target.name}") as phase:
            # Everything that can reject this run happens inside the block — the
            # preset resolves in there — so the zone being replaced is held aside
            # for it rather than removed ahead of it.
            try:
                with _replacing_source_zone(target, active=replacing):
                    materialized = _materialize_profile_directory(
                        target,
                        preset,
                        set_pairs,
                        profile_name=_directory_derived_name(target.name),
                        seed_dirs=WRITE_ONCE_DIRS if first_ever else None,
                    )
            except BuildProfileError as e:
                # Reaching here means a packaging problem, not a user mistake —
                # the helper raises UsageError for everything the caller could
                # have got wrong. Abort (exit 1) keeps that distinct from usage
                # errors (exit 2).
                _discard_created_root(target, created=created)
                logger.error("✗ %s", e)
                raise click.Abort() from e
            except BaseException:
                _discard_created_root(target, created=created)
                raise
            phase.step(f"settings and data from preset {preset}")

            name = materialized.profile_name
            # Read from the repo that was written rather than from the preset
            # name, so the README names `agent/rules/` exactly where a repo has
            # one. Imported here, not at module scope: `osprey --help` must not
            # pull in the build pipeline (TR-2).
            from .build_persistence import FACILITY_RULE_RELPATH

            facility_rule = (target / FACILITY_RULE_RELPATH).is_file()
            # Driven off the table rather than four calls written out: the set of
            # files this command authors and the set the --force promise names are
            # then the same object, not two lists that agree today. The README is
            # held back to the end of the stage, because it describes the rest.
            for filename, build_text in WRITE_ONCE_FILES.items():
                if build_text is _repo_readme:
                    continue
                _write_if_absent(
                    target / filename,
                    build_text(name, materialized.seeded, facility_rule, frozenset()),
                )
            for relative in _STATE_DIRS:
                (target / relative).mkdir(parents=True, exist_ok=True)

            # Emitted through the same engine `osprey scaffold ci` re-runs, so a
            # repo created today and one re-scaffolded a year from now carry the
            # same files.
            deploy_files = _emit_ci(target, declared=materialized.deploy_declared)

            # Last, so it names an entry exactly where the repo has it: what the
            # preset materialized, what was seeded, and the CI pair.
            for filename, build_text in WRITE_ONCE_FILES.items():
                if build_text is _repo_readme:
                    _write_if_absent(
                        target / filename,
                        build_text(
                            name, materialized.seeded, facility_rule, _absent_entries(target)
                        ),
                    )
            phase.step("repo scaffolding")

            # Before the initial commit, which has to carry the stamps: CI reads
            # the release to install from the committed `.osprey/format`.
            stamp_lines = _stamp_written_repo(target, first_ever=first_ever)

            # No step of its own: whatever git did or did not do, `_report`
            # below says so in a sentence, and saying it twice in two shapes is
            # exactly the duplication this feature is removing.
            git_note = _bootstrap_git(target, no_git=no_git)

        _report(target, materialized, deploy_files, git_note)
        for line in stamp_lines:
            output.warn(line)

        # After the report, and about the repo that was already here rather
        # than the one just written: a `--force` run restores the block that
        # names the server, and never the package it starts.
        for entry, module in _missing_server_packages(materialized.resolved.mcp_servers, target):
            output.warn(
                f"profile.yml declares {entry} but "
                f"{repo_layout.display_path(MCP_SERVER_SOURCE_DIR, module)}/ is missing; "
                "delete the block too, or copy the package back.",
                "Every session otherwise waits 20 s for a server that cannot start.",
            )

        # After the repo exists and before anything is built or started. The
        # repo root is what `reset_deployment` reads to resolve the project
        # name and plan the removals, so it cannot run earlier; and the state
        # it removes is what a `--up` below would otherwise inherit, so it
        # must not run later.
        if reset:
            # Imported here, not at module scope: this command is lazy-loaded,
            # and `reset` pulls in the whole deployment stack.
            from osprey.deployment.reset import (
                ForeignCheckoutError,
                HostRecordRunningError,
                ResetOutcome,
                reset_for_reinit,
            )

            from .foreign_refusal import render_foreign_refusal

            # Read before the reset, which removes the deployment record they
            # read first: the sweep below and its remedy name what the last
            # start drove.
            runtime = _runtime_binary(target)
            project = _reset_project_name(target)

            # The condensed form, not `reset_deployment`: the full destruction
            # plan is the text a standalone `osprey reset` asks an operator to
            # confirm against, and nothing is being confirmed here. The chained
            # reset reports what it removed and what it kept as steps of this
            # phase, and a reset with nothing to do closes the phase saying so
            # instead of printing an empty plan.
            try:
                with reporter.phase(f"Discarding the previous {target.name}") as phase:
                    if reset_for_reinit(target) is ResetOutcome.NOTHING_TO_DO:
                        phase.done("nothing from a previous run to remove")
            except ForeignCheckoutError as e:
                # `osprey reset` has always caught this and rendered it; this
                # path never did, so the same deliberate guard reached click as
                # a traceback here and as a refusal there. A traceback is the
                # loudest way the CLI can say "this is a bug in OSPREY", which
                # is the opposite of what happened: nothing was touched, on
                # purpose, and the operator has two ways forward.
                _abort_foreign_reset(target, e, render_foreign_refusal)
            except HostRecordRunningError as e:
                # A host-local record still holds the store `--reset` would
                # remove. Refused before the first removal, in the refusal
                # shape `osprey reset` uses for the same guard; exit 1 says
                # nothing was touched. Unmarked: the phase it left through
                # has printed its own ✗.
                output.fail(e.SUMMARY, e.cause, e.REMEDY, mark=False)
                output.report("")
                output.report(
                    f"{target.name}/ was created. Nothing was built and nothing was started."
                )
                raise click.exceptions.Exit(1) from None

            # `reset` removes only what carries this checkout's repo-id label,
            # so a deployment predating that label survives it — correctly, since
            # ownership cannot be proved. But this flag promised a clean start,
            # and continuing without one walks into the stale-volume refusal
            # further down, whose remedy is `osprey reset`: the very thing that
            # just declined. Stop here and name the actual obstacle instead.
            survivors = _surviving_project_resources(runtime, project)
            if survivors:
                _abort_incomplete_reset(target, survivors, runtime, project)

        if start:
            _chain_up(ctx, target, detached=detached, dev=dev)

        # The chain's single card, printed by the verb that owns the run: the
        # `build` and `up` inside `_chain_up` find this reporter installed and
        # leave it to here, so `init --up -d` ends with one card describing the
        # deployment that is now running rather than three. An ATTACHED
        # `init --up` never arrives — compose replaced this process.
        print_summary_card(target, "running" if start else "created")


def _revalidate(directory: Path | None, *, preset: str | None, conflicts: dict[str, bool]) -> None:
    """``osprey init --revalidate``: bring an existing repo up to date and print the diff.

    It edits a repo that exists, so every flag that makes or remakes one is
    refused with it rather than silently ignored. ``--preset`` is the one it
    takes: the preset the profile is filled from.
    """
    named = [flag for flag, given in conflicts.items() if given]
    if named:
        raise click.UsageError(
            f"--revalidate rewrites an existing repo in place and cannot be combined "
            f"with {', '.join(named)}."
        )
    target = Path(directory).resolve() if directory is not None else Path.cwd().resolve()
    if not (target / PROFILE_FILENAME).is_file():
        raise click.UsageError(
            f"--revalidate rewrites an existing deployment repo, and {target} holds no "
            f"profile.yml. To create one, run `osprey init <dir> --preset <name>`."
        )
    from .init_revalidate import revalidate_repo

    try:
        result = revalidate_repo(target, preset=preset)
    except BuildProfileError as e:
        raise click.UsageError(str(e)) from e
    if not result.changed and result.manual_steps:
        output.report(f"{target}: nothing to rewrite here; the steps below are left to you.")
    elif not result.changed:
        output.report(f"{target}: already current; nothing to rewrite.")
    else:
        click.echo(result.diff, nl=False)
        output.report(
            f"Rewrote {len(result.changed)} file(s) in {target}. Review the diff and commit."
        )
    if result.switched_from:
        output.note(
            f"profile.yml was made from the {result.switched_from} preset and now follows "
            f"{result.preset}: every `config:` key {result.preset} has and it lacks was filled in."
        )
    for rel in result.filled_once:
        output.note(
            f"{rel} predates preset tracking and its preset has changed since it was "
            f"written, so every `config:` key the preset has and it lacks was filled in, "
            f"this once."
        )
    if result.providers_kept:
        output.note(f"Kept your own provider entries: {', '.join(result.providers_kept)}")
    if result.saved_copy:
        output.note(
            "Recorded what the presets produce today in .osprey/preset-base/; commit it "
            "with the rest. A change you drop from the diff is not offered again."
        )
    if result.retired_keys or result.retired_policies:
        output.report("Deleted retired keys:")
        for line in [*result.retired_policies, *result.retired_keys]:
            output.note(line)
    if result.applied:
        output.report(f"Applied {len(result.applied)} change(s) the presets made:")
        for line in result.applied:
            output.note(line)
    for key, reason in result.skipped.items():
        output.note(f"Left for you: {key}: {reason}")
    if result.left_for_you:
        output.report("Preset changes left for you (not applied; not shown again):")
        for line in result.left_for_you:
            output.note(line)
    if result.manual_steps:
        output.report("Left for you to do by hand:")
        for step in result.manual_steps:
            output.note(step)


def _reset_project_name(target: Path) -> str:
    """The compose project ``--reset`` sweeps and names in its remedies.

    The project the deployment record names, the one the last start drove.
    Without a readable record, the ``project_name:`` the repo's profile records — through the host's
    variant overlay when one is selected, which may rename the instance — when
    the profile can be read; otherwise the folder name, normalized the way
    :func:`~osprey.deployment.compose_generator.resolve_project_name` normalizes
    every fallback. The probe and every printed command read this one answer,
    so a remedy never filters on a name the sweep did not use.
    """
    import yaml

    from osprey.deployment.compose_generator import resolve_project_name
    from osprey.deployment.deployment_record import deployed_project
    from osprey.deployment.errors import DeploymentRecordError

    from .variant_selection import active_variant_overlay

    with suppress(DeploymentRecordError):
        recorded = deployed_project(target)
        if recorded is not None:
            return recorded

    declared: object = None
    for layer in (target / PROFILE_FILENAME, active_variant_overlay(target)):
        if layer is None or not layer.is_file():
            continue
        try:
            document = yaml.safe_load(layer.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(document, dict) and document.get("project_name"):
            declared = document["project_name"]
    return str(
        resolve_project_name(
            {"project_name": str(declared)} if declared else {"project_root": str(target)}
        )
    )


def _surviving_project_resources(runtime: str, project: str) -> list[str]:
    """Containers and volumes still labelled for this project after a reset.

    Read-only, and label-scoped to the compose project rather than to the
    checkout: the point is to find exactly what ``reset``'s ownership proof
    could NOT account for, so the narrower filter would report nothing every
    time.

    An unreachable runtime yields ``[]`` — a reset that could not run at all has
    already failed loudly, and inventing a second failure here would only bury
    the first.

    Args:
        runtime: The container runtime binary the sweep runs
            (:func:`_runtime_binary`). Passed in rather than resolved here so
            the probe and the refusal that reports its findings can only ever
            name the same binary.
        project: The compose project to sweep (:func:`_reset_project_name`),
            read before the reset for the same reason.
    """
    from osprey.deployment.reset import RuntimeProbe

    try:
        probe = RuntimeProbe(runtime)
        return [
            f"{resource.kind} {resource.name}"
            for resource in (
                *probe.containers_for_project(project),
                *probe.volumes_for_project(project),
            )
        ]
    except Exception:  # see docstring: never mask the real failure
        return []


def _abort_foreign_reset(
    target: Path,
    error: ForeignCheckoutError,
    render: Callable[..., None],
) -> None:
    """Stop a ``--reset`` that met another checkout's resources, and say why.

    The refusal itself belongs to ``reset`` and is rendered by its shared
    renderer, unchanged. What this verb adds is the second way out: whoever ran
    ``osprey reset`` asked to destroy something and has one option, to go and do
    it where it lives, but whoever ran ``osprey init`` asked to CREATE something
    and has another. Deploying this copy under a name of its own leaves the
    other deployment alone and is the option a second checkout usually wants, so
    it is named rather than left for the operator to think of.

    ``mark=False``: the phase this left through has printed its own ✗ already,
    and a second one reads as a second failure.
    """
    render(
        error,
        "--reset",
        extra_remedy=(
            f"deploy this copy under a name of its own, which leaves that one alone: "
            f"`osprey init {target.name}-2 ...`"
        ),
        mark=False,
    )
    # Not a repeat of the refusal's own "nothing was stopped or removed": that
    # is about the OTHER deployment's containers, and this is about this one.
    # The scaffold above did get written, so saying nothing at all here would
    # leave an operator guessing what is now on disk.
    output.report("")
    output.report(f"{target.name}/ was created. Nothing was built and nothing was started.")
    raise click.Abort()


def _runtime_binary(target: Path) -> str:
    """The container runtime binary the ``--reset`` sweep runs.

    The runtime the deployment record names, the one the last start drove;
    without a readable record, the one this host resolves. Resolved once for
    the sweep: the probe below runs it and the refusal prints it, and a remedy
    naming a runtime other than the one that found the resources would not be a
    command the operator can paste. An unresolvable runtime falls back to
    ``docker`` — the refusal must still print something to run, and a probe
    against a runtime that is not there fails the same way either resolution
    would.
    """
    from osprey.deployment.deployment_record import deployed_runtime
    from osprey.deployment.errors import DeploymentRecordError
    from osprey.deployment.runtime_helper import get_runtime_command

    with suppress(DeploymentRecordError):
        recorded = deployed_runtime(target)
        if recorded is not None:
            return recorded
    try:
        return get_runtime_command({})[0]
    except Exception:
        return "docker"


def _abort_incomplete_reset(target: Path, survivors: list[str], runtime: str, project: str) -> None:
    """Stop a ``--reset`` that could not actually clear the name it was given.

    Args:
        target: The project directory ``--reset`` was asked to clear.
        survivors: The labelled resources the sweep left behind.
        runtime: The container runtime binary this host resolves
            (:func:`_runtime_binary`), which the printed commands are spelled
            with. The compose project LABEL keeps its ``com.docker.compose``
            name on every runtime — podman-compose writes it too.
        project: The compose project the sweep read (:func:`_reset_project_name`).
    """
    logger.error(
        "✗ --reset could not clear %s: %d resource(s) of this project remain.\n\n%s\n\n"
        "`osprey reset` removes only what carries this checkout's `com.osprey.repo-id` "
        "label, and these were created before that label existed. It cannot prove they "
        "belong to this repo, so it leaves them alone, which is what keeps one checkout "
        "from destroying another's.\n\n"
        "Remove them yourself, once, and every later deployment of this name will carry the "
        "label and reset cleanly:\n"
        "    %s ps -aq --filter label=com.docker.compose.project=%s | xargs %s rm -f\n"
        "    %s volume ls -q --filter label=com.docker.compose.project=%s | xargs %s "
        "volume rm\n\n"
        "Nothing was built and nothing was started.",
        target.name,
        len(survivors),
        "\n".join(f"    {line}" for line in survivors),
        runtime,
        project,
        runtime,
        runtime,
        project,
        runtime,
    )
    raise click.Abort()


def _write_if_absent(path: Path, text: str) -> bool:
    """Write *path* only when nothing is there; report whether it was written.

    These files are the facility's from the moment they exist, so even --force
    leaves them: re-materializing a source zone must not discard a README
    somebody rewrote or a CI job somebody added.
    """
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return True


def _emit_ci(target: Path, *, declared: bool) -> list[ScaffoldedFile]:
    """Emit the CI pipeline and health check, if the profile says where to deploy.

    Deployment coordinates are opt-in and a fresh profile has none: every preset
    ships the ``deploy:`` block commented out, so a repo created from one is
    complete apart from these two files. That is decided from the materialized
    profile rather than by catching the engine's error, which reports a missing
    block as a failure — correct for ``osprey scaffold ci``, whose entire job it
    is, and wrong for a creation that never promised a pipeline.

    Emission is never forced, whatever ``osprey init --force`` was given.
    ``--force`` is scoped to the source zone, and the CI files are not in it:
    they are in :data:`PRESERVED_BY_FORCE`, which is a promise this function
    would break by threading ``force`` through. Regenerating a pipeline that
    carries no marker of ours — one somebody hand-wrote — is
    ``osprey scaffold ci``'s job, and it has a ``--force`` of its own to say so
    with. Without the marker the engine reports the file and leaves it alone,
    which is what the summary then shows.
    """
    if not declared:
        return []

    from .deploy_scaffold import scaffold_deploy_files

    # Both destinations are the engine's own now — the repo root's profile, and
    # the health check beside it — so this passes neither. The layout has one
    # shape, and a caller able to choose either path could put the check
    # somewhere the emitted pipeline does not look.
    return scaffold_deploy_files(target, force=False)


def _missing_server_packages(
    resolved_mcp_servers: Mapping[str, McpServerDef],
    target: Path,
) -> list[tuple[str, str]]:
    """The servers this profile declares whose package is not in the repo.

    The entry and the package it starts are two halves of one thing, and only
    one half is write-once: a repo whose ``agent/mcp_servers/<module>/`` was deleted
    still gets its ``profile.yml`` written again by ``--force``, live block and
    all. Nothing puts the package back, and the sessions that follow each wait
    out the client's start-up timeout on a command that cannot import anything.

    Only the pairing this repo owns is judged. A server reached over the
    network has no package here, and one started from a program already on the
    host has one this command cannot see, so both read as fine. What is left is
    the shape the build supports: ``-m <module>`` run against the copy of this
    directory the build puts under the output zone, which is what makes the
    module name in the arguments a directory name in the repo.

    Args:
        resolved_mcp_servers: The ``mcp_servers`` block of the resolved profile.
        target: The repo root the packages sit in.

    Returns:
        One ``(entry name, module)`` pair per unpaired entry, in profile order.
    """
    convention = convention_for(MCP_SERVER_SOURCE_DIR)
    if convention is None:  # pragma: no cover - the row is part of the table
        return []
    # What the build copies the packages into, and so what an entry's
    # PYTHONPATH says when the package it wants is one of this repo's.
    build_zone = f"/{BUILD_OUTPUT_DIR}/{convention.destination}"

    unpaired: list[tuple[str, str]] = []
    for name, server in resolved_mcp_servers.items():
        if server.url:
            continue
        if build_zone not in server.env.get("PYTHONPATH", ""):
            continue
        args = list(server.args)
        if "-m" not in args:
            continue
        position = args.index("-m") + 1
        if position == len(args):
            continue
        module = args[position]
        if not (target / convention.source / module).is_dir():
            unpaired.append((name, module))
    return unpaired


def _report(
    target: Path,
    materialized: _MaterializedProfile,
    deploy_files: list[ScaffoldedFile],
    git_note: str,
) -> None:
    """List what the new repo holds and which parts are the user's to edit.

    Someone meets this layout for the first time here, so the report names only
    the entries they make decisions about. The plumbing they never open --
    ``.gitignore``, ``.env.example``, ``ops/ci-extra.yml``, ``build/`` -- is in the
    README, which the last row points at.

    Written through the reporter rather than with ``click.echo``: on a terminal
    the reporter's console owns a live region, and a raw write to the same
    stream lands INSIDE it -- half a report under a table that repaints over it.
    See :meth:`~osprey.cli.phase_reporter.PhaseReporter.echo`; off a terminal it
    is byte-for-byte what ``click.echo`` wrote, which is the parity the tests
    pin.
    """
    from .phase_reporter import current_reporter
    from .profile_card import print_profile_card
    from .profile_cmd import _skipped_keys_note

    echo = current_reporter().echo

    echo(f"✓ Created {target.name}")
    echo("")
    for line in _entry_list(target, materialized):
        echo(line)
    echo(f"\n  {git_note}")

    if materialized.skipped_shell_keys:
        # Named rather than dropped in silence: they exported these, and have to
        # be able to account for the omission.
        echo(f"  {_skipped_keys_note(materialized.skipped_shell_keys)}")

    for line in _ci_report(deploy_files, target):
        echo(line)

    # Last, so the report keeps its shape: files first, then what the profile
    # those files describe consists of. It stays on screen through everything a
    # chained `--up` does, which is the point — the composition is what someone
    # reads while the containers pull.
    print_profile_card(materialized.resolved, materialized.layer_deltas)


#: What a layer directory's row in :func:`_entry_list` says its files are, by
#: the kind word the directory's files are read as.
_LAYER_ENTRY_NOTES: dict[str, str] = {
    "tier": "the logins of your assistant",
}


def _entry_list(target: Path, materialized: _MaterializedProfile) -> list[str]:
    """The entries someone edits, one line each, with what the entry is for."""
    from .profile_root import layer_files

    by_dir: dict[str, list[str]] = {}
    for _kind, layer in layer_files(target):
        by_dir.setdefault(layer.parent.name, []).append(layer.stem)
    rows: list[tuple[str, str]] = [
        (PROFILE_FILENAME, "your assistant's settings; edit this"),
    ]
    entry_notes = (
        ("facility", "channel lists and facility docs; edit these"),
        ("web", "the screens and pages the web panels show"),
    )
    rows += [
        (f"{repo_layout.entry(key).path}/", note)
        for key, note in entry_notes
        if (target / repo_layout.entry(key).path).is_dir()
    ]
    rows += [
        (f"{dirname}/", f"{_LAYER_ENTRY_NOTES[kind]}: {', '.join(by_dir[dirname])}")
        for dirname, kind in LAYER_DIR_KINDS.items()
        if dirname in by_dir
    ]
    rows += [
        (".env", _env_note(target, materialized)),
        (ENV_SHARED_FILENAME, "settings shared by every host; your .env wins"),
        ("README.md", "what everything here does"),
    ]

    width = max(len(name) for name, _ in rows)
    return [f"  {name.ljust(width)}   {note}" for name, note in rows]


def _env_note(target: Path, materialized: _MaterializedProfile) -> str:
    """What happened to the secrets file, in one clause.

    Three outcomes, and the remedy differs: keys were seeded (from the shell
    and/or the profile's own ``env.defaults`` — the file's section banners say
    which is which), nothing was exported at all, or what was exported belongs
    to providers this assistant does not use.
    """
    from osprey_connectors.dotenv import parse_dotenv_file

    from .templates.scaffolding import provider_api_key_entries

    env_path = target / ".env"
    # A file that sets nothing (the header alone, written so a profile that
    # publishes its demo logins can start) is still an empty secrets file.
    keys = sorted(parse_dotenv_file(env_path)) if env_path.is_file() else []
    if keys:
        taken = ", ".join(keys)
        # A .env holding only profile-declared defaults is seeded but not yet
        # usable: the provider key is still the operator's to add, and that
        # remedy must not disappear just because the file exists now.
        if not {entry["var"] for entry in provider_api_key_entries()}.intersection(keys):
            return f"seeded: {taken}. Add your API key; not in git"
        return f"seeded: {taken}. Not in git"
    if materialized.skipped_shell_keys:
        return "empty; no key for the providers this assistant uses"
    return "empty; copy .env.example and add your API key"


def _ci_report(emitted: list[ScaffoldedFile], target: Path) -> list[str]:
    """What the CI emission did, when it did anything.

    The no-pipeline case says nothing at all. It is by far the common one on a
    fresh repo, and it is not a problem: running the assistant on a shared
    server is a later job, and someone creating their first deployment has no
    question here to answer. The README covers it when they get there.

    A refusal already names its remedy (the engine's per-file reason ends with
    the ``osprey scaffold ci --force`` re-run), so the trailer only has to say
    why *this* command's ``--force`` is not it: init's flag cannot regenerate a
    CI file (see :func:`_emit_ci`).
    """
    if not emitted:
        return []

    lines = ["\nDeployment files, generated from profile.yml:"]
    for scaffolded in emitted:
        relative = scaffolded.path.relative_to(target)
        if scaffolded.refused:
            lines.append(f"  {relative} not written: {scaffolded.reason}")
        else:
            lines.append(f"  {relative} ({scaffolded.action})")

    if any(scaffolded.refused for scaffolded in emitted):
        lines.append(
            "  (`osprey init` never regenerates a CI file. `osprey scaffold ci --force` does.)"
        )
    return lines
