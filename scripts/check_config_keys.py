#!/usr/bin/env python3
"""Config-key resurrection guard — executes ``osprey/profiles/config_key_manifest.yml``.

The manifest records, for every dotted key a deployment's rendered config
carries, either the code fragment that reads it or the structural reason it has
no independent reader. A rendered config comes from two places, and the
guard reads both: the framework template
(``templates/project/config.yml.j2``), which writes only what the BUILD derives,
and the ``config:`` block of each shipped root preset, which is the operator's
own document and holds everything else. Each bundled shared login
(``render_contexts.shared``, ``lists: own`` files in ``presets/tiers/``) is a
third kind of document: its ``config:`` is composed over a host root preset
exactly as a build composes a shared login's render, so a key only a shared
login states has its writer in the union. The manifest also records the keys this
branch deleted, the code sites that went with them, and the assets whose
continued existence is load-bearing. A deployment's applications are a fourth:
the keys the build projects from them are rendered through a fixture deployment
(``render_contexts.application_deployment``) and described once per family
(``services.<app-container>.*`` and its peers), never once per application.

This tool re-derives all of that against the working tree on every run.

Failure modes
-------------
1. ``unmapped-key``      a rendered key with no manifest disposition
2. ``phantom-key``       the mirror of 1: a manifest entry nothing renders any
                         more, or one flagged ``rendered: false`` that a
                         source has started rendering again
3. ``evidence``          an ``evidence`` regex that no longer matches src/osprey
4. ``resurrection``      a ``deleted`` path back in the rendered union, in a
                         preset ``config:`` dotted override, or in the loader's
                         synthesized defaults
5. ``orphan-site``       an ``orphan_sites`` regex that matches again
6. ``parity``            an ``all-templates`` key missing from a preset, or a
                         ``same-value`` key two presets state differently
7. ``panel-port``        a ``# osprey:panel-port`` marker set that drifted
8. ``default``           a key with no ``default:``, a ``default: required``
                         that is not a posture-floor key (or a posture-floor
                         key without one), or a ``derived`` / ``no-fallback``
                         entry with no ``default_note``
9. ``union-size``        the manifest's record of how many paths the render
                         matrix produces is stale, or missing
10. ``layout``           a ``default:`` line stranded below a comment block
                         instead of sitting inside the entry it belongs to
11. ``preset-count``     manifest prose, or a page that describes presets, that counts them
12. ``path-decision``    a key that may name a filesystem path with no ``path:``
                         decision, a malformed one, or a ``path: protect`` set
                         that differs from the build's protected-path table

plus the manifest's own consistency checks (covered-by chains, evidence
vacuity, governed sets, keeps, absent paths) and a self-test
that every Jinja conditional branch is still covered by the render matrix.

Regex engine
------------
``re.M`` is applied to EVERY pattern, not only ``multiline: true`` ones. The
manifest's regexes were authored and verified with grep, which is line-based,
so ``^`` means "start of line" throughout. Without ``re.M`` those patterns
anchor at the start of the whole file and silently report zero matches —
manufacturing exactly the cannot-fail check the back-test exists to detect.
``multiline: true`` means something else: the pattern SPANS newlines, so it
needs whole-file text rather than a line-at-a-time reader. Reading whole files
with ``re.M`` serves both.

Usage
-----
    python scripts/check_config_keys.py
    python scripts/check_config_keys.py --back-test
    python scripts/check_config_keys.py --back-test <commit>

The back-test proves every orphan regex is falsifiable — it must match at the
recorded merge-base and not on the branch. It shells out to git and extracts
the base tree, so it needs the repository's history. Every ``config-keys``
run (CI and both gate tiers) includes it.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The manifest ships INSIDE the package, beside ``providers.yml``, because
#: ``osprey config --defaults`` renders its ``default:`` column at run time and a
#: wheel carries only ``src/osprey``. This script is developer-time and runs from
#: a checkout, so it addresses the file by repo-relative path; the runtime reader
#: resolves the same file through ``importlib.resources`` (see
#: ``osprey.profiles.providers.packaged_catalog_path`` for the shape).
DEFAULT_MANIFEST = REPO_ROOT / "src" / "osprey" / "profiles" / "config_key_manifest.yml"

#: The manifest's own filename, excluded from every source scan below.
#:
#: Moving the file into the package put the ledger INSIDE the tree the guard
#: greps, and the ledger names every deleted key and quotes every reader
#: fragment. Unexcluded it makes both text checks answer themselves: eleven
#: orphan regexes matched their own `deleted:` entries, and — the silent half —
#: every `evidence` regex would have matched the entry that spells it, so a key
#: whose reader was deleted would stay green forever. Excluded by NAME rather
#: than by path so a guard pointed at a temporary tree behaves the same way.
MANIFEST_FILENAME = "config_key_manifest.yml"

REQUIRED_SECTIONS = ("keys", "deleted", "orphan_sites", "render_contexts")

# Reader evidence may live in the framework tree or in an extracted workspace
# member: osprey-connectors (config/logger/connectors moved there; the src/osprey
# paths are compatibility shims with no reader bodies), osprey-facility (the
# description's served-config reader) or osprey-panels.
EVIDENCE_ROOTS = (
    "src/osprey",
    "packages/osprey-connectors/src/osprey_connectors",
    "packages/osprey-facility/src/osprey_facility",
    "packages/osprey-panels/src/osprey_panels",
)
#: The upgrade entries, excluded from every source scan below. An entry spells
#: the keys of the releases it upgrades from, so a key it names is not one the
#: framework reads.
UPGRADE_ENTRY_DIRS = (
    "src/osprey/upgrade/entries",
    "packages/osprey-facility/src/osprey_facility/entries",
)
PRESET_DIR = "src/osprey/profiles/presets"

#: The files whose prose describes the presets; ``preset-count`` reads them
#: beside the manifest's prose. A missing file fails the check, so a moved file
#: moves here.
PRESET_PROSE_FILES = (
    ".github/workflows/ci.yml",
    ".github/workflows/release.yml",
    "docs/source/how-to/build-profiles.rst",
    "plugins/osprey/skills/housekeeping/SKILL.md",
    "plugins/osprey/skills/release/SKILL.md",
    "scripts/config_key_parity.md",
    "src/osprey/cli/build_profile_emit.py",
    "tests/cli/test_emit_partition.py",
    "tests/cli/test_example_server_launch.py",
    "tests/cli/test_init_revalidate_fill.py",
    "tests/cli/test_posture_floor.py",
    "tests/cli/test_profile_annotations.py",
    "tests/deployment/test_ci_workflow_wiring.py",
    "tests/mcp_server/workspace/test_setup_tools.py",
    "tests/profiles/test_preset_connector_prose.py",
    "tests/profiles/test_simulation_models_key.py",
    "tests/profiles/test_simulation_tick_s_key.py",
    "tests/templates/test_graphdb_preset_block.py",
)

#: Phrases that count presets and stay, keyed by the one file of
#: ``PRESET_PROSE_FILES`` each is declared in, with the reason. A count inside
#: a phrase passes in that file only; a phrase its file does not hold fails, so
#: an exception leaves with the text it excused.
PRESET_COUNT_EXCEPTIONS: dict[str, dict[str, str]] = {}

#: The union's non-preset half: the framework template's renders, under one
#: name so a failure can say which side of the config a key came from.
FRAMEWORK_SOURCE = "framework"

#: The suffix naming a preset's deploying render — its config after every
#: service injector ran — as a union source of its own.
INJECTED_SUFFIX = "+injectors"

#: The source naming the fixture deployment's render, past what its own profile
#: states, which is what the build projects from its applications.
APPLICATION_SOURCE = "application-deployment+projection"

#: A root preset carries one ``# osprey:panel-port <name>`` stanza per
#: panel-port entry, and the rule is a NAME correspondence with the
#: web-server registry — not an arithmetic one. Counting markers pins the wrong
#: property: a renamed marker keeps the count identical, and a newly registered
#: server that no preset documents is invisible to a count. The names are
#: parsed and reconciled against FRAMEWORK_WEB_SERVERS, so the registry is the
#: source for WHICH panels exist.
#:
#: The stanzas live in the root PRESETS and not in the framework template because
#: the preset is the document an operator edits: ``osprey init`` copies it out
#: as ``profile.yml``, comments and all, while the framework template's output
#: is regenerated by every build and never hand-edited. A panel port is exactly
#: the kind of fact an operator has to be able to find in the file in front of
#: them.
PANEL_PORT_MARKER = "osprey:panel-port"
PANEL_PORT_MARKER_RE = re.compile(rf"{re.escape(PANEL_PORT_MARKER)}\s+([A-Za-z0-9_-]+)")

# A number word from "two" up, any numeral, or "both" within two words before
# "preset(s)" counts presets. "One" is never a count: it is a pronoun, an
# article or a distributive ("one ... per preset"), and a sentence about a
# single preset cannot go stale by a preset being added. A quantifier such as
# "every root preset" passes: it stays true as presets are added. So does a
# threshold ("no two", "at least two", "fewer than two"), which states a rule
# rather than how many presets ship.
PRESET_COUNT_RE = re.compile(
    r"(?<!\bno\s)(?<!\bleast\s)(?<!\bthan\s)"
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|both|\d+)\b"
    r"(?:\s+[\w`'-]+){0,2}?\s+presets?\b",
    re.IGNORECASE,
)
PATTERN_FIELDS = frozenset({"evidence", "regex"})

#: A bare-word ``evidence`` regex appearing in more than this many files proves
#: nothing — it would keep matching after its reader was deleted. See the
#: manifest header for the 62 first-draft regexes this threshold retired.
EVIDENCE_VACUITY_MAX_FILES = 30  # raised from 25: the posture and protected-set
# test suites (posture clamp/hook/connector, write gates) legitimately mention
# channel_write; the cap is a vacuity heuristic, not a budget

#: ``api.providers`` was the first data-map: provider NAMES are user-extensible
#: data, so leaves below it are shape-checked, never enumerated. The rule is now
#: read off the manifest's own ``data-map: true`` entries rather than hardcoded
#: here — the preset surface brought three more (the web-terminal render
#: catalog, the user roster's own subtree, and the web workspace's named panel
#: layouts), and a second hardcoded regex per data map is how the two
#: definitions drift.

#: The keys a build refuses to render without, checked over the rendered config
#: by ``_missing_posture_errors``. Every one of them decides a posture that has
#: no safe silent answer — which connector is spoken to, whether writes are
#: gated, whether the run is observable — so the manifest may not offer a
#: fallback for them, and ``default: required`` is the only reading allowed.
#: Spelled here rather than imported so the guard stays a standalone script.
POSTURE_FLOOR_KEYS = frozenset(
    {
        "control_system.type",
        "archiver.type",
        "approval.enabled",
        "approval.default_policy",
        "hooks.debug",
    }
)

#: ``facility_knowledge.bundle_path`` joins them in the ``default:`` column
#: without being a posture key: the OKF panel is gated on the SECTION being
#: present, and a section that names no bundle has nothing to serve, so there
#: is no fallback to record either.
REQUIRED_DEFAULT_KEYS = POSTURE_FLOOR_KEYS | {"facility_knowledge.bundle_path"}

#: ``default:`` values that are not a literal, and what each one claims.
#:
#: ``required``     no fallback exists and none may be invented — see above.
#: ``n/a``          the leaf has no independent reader; the parent block's own
#:                  default covers it (the ``covered-by`` / ``data-map`` case).
#: ``derived``      the fallback is computed at read time — a port from the
#:                  layout, an image from the registry/tag axes, or another
#:                  config key this one falls through to.
#: ``no-fallback``  the reader supplies none: it raises, or the surface goes
#:                  off, or nothing reads the key at all yet.
#:
#: ``derived``, ``no-fallback`` and ``required`` say nothing on their own, so
#: each one must carry a ``default_note:`` naming the derivation, the
#: consequence, or the values the key accepts. Without that rule the three
#: would be an escape hatch from reading the code, which is the whole point of
#: the column: "you must set this" leaves a reader holding only the ledger with
#: nowhere to learn what may be set. A literal default carries no note: the
#: literal is the whole answer, so prose beside one is an excuse for it or a
#: sign the sentinel is wrong. ``n/a`` carries none either — a ``covered-by``
#: leaf is answered by its parent.
DEFAULT_SENTINELS = frozenset({"required", "n/a", "derived", "no-fallback"})
DEFAULT_SENTINELS_NEEDING_NOTE = frozenset({"derived", "no-fallback", "required"})


#: Words that, as a whole ``_``-separated word of a key's last segment (or its
#: plural), say the key may name a filesystem location. A key carrying one must
#: decide whether the build protects it (failure mode 12).
PATH_TOKENS = frozenset(
    {
        "path",
        "dir",
        "file",
        "bundle",
        "root",
        "ca",
        "cert",
        "mount",
        "module",
        "plugins",
        "corpora",
        "source",
        "panels",
        "notices",
        "python",
        "dataset",
        "schemas",
        "store",
        "template",
        "script",
        "seed",
        "folder",
        "location",
        "socket",
        "library",
    }
)

#: The reasons the key table exempts a path-valued key with. An exemption may
#: also give its own words; these are offered in the failure message.
PATH_EXEMPT_REASONS = (
    "not-a-path",
    "already-confined",
    "derived-not-statable",
    "runtime-output",
    "other-container-filesystem",
)


def path_token(key: str) -> str | None:
    """The path-like word in *key*'s last segment, or ``None``."""
    for word in key.rsplit(".", 1)[-1].split("_"):
        for suffix in ("", "s", "es"):
            if suffix and not word.endswith(suffix):
                continue
            stem = word[: len(word) - len(suffix)] if suffix else word
            if stem in PATH_TOKENS:
                return word
    return None


def stated_strings(value: Any, *, into_mappings: bool = False) -> list[str]:
    """The strings a stated value carries: itself, or a list's members."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [s for item in value for s in stated_strings(item, into_mappings=into_mappings)]
    if into_mappings and isinstance(value, dict):
        return [s for item in value.values() for s in stated_strings(item, into_mappings=True)]
    return []


def emitter_row_matches(row_key: str, key: str) -> bool:
    """Whether manifest *key* is the key an emitter row names.

    The row's ``<name>`` stands for any one stated segment. A manifest family
    placeholder (``services.<app-container>``) describes keys the build derives,
    never ones a profile states, so it matches only the same placeholder.
    """
    wanted, parts = row_key.split("."), key.split(".")
    return len(wanted) == len(parts) and all(
        w == p or (w.startswith("<") and not p.startswith("<"))
        for w, p in zip(wanted, parts, strict=True)
    )


def sentinel_lookalike(value: object) -> str | None:
    """The sentinel *value* was meant to be, when it is not exactly one.

    ``no_fallback``, ``Derived``, ``N/A`` are strings a reader takes for
    sentinels and every check here takes for literals — the worst of both, and
    silent: such a key would sail past the note rule and then be rendered by
    ``osprey config --defaults`` as though ``no_fallback`` were a real default
    value. Normalising the way a person would mistype tells them apart from a
    genuine literal, which is never one word from this vocabulary.
    """
    if not isinstance(value, str) or value in DEFAULT_SENTINELS:
        return None
    normalized = value.strip().casefold().replace("_", "-").replace(" ", "-")
    return normalized if normalized in DEFAULT_SENTINELS else None


#: File separator for the concatenated per-root text. A line holding a single
#: NUL cannot appear inside a source file, so no pattern — including the one
#: ``multiline: true`` entry — can match across a file boundary.
_SEP = "\n\x00\n"

#: Read source text once per (tree, root) for the whole process. The evidence
#: scan asks ~120 questions of the same 22 MB and the test suite instantiates
#: the guard a dozen times over one tree; keys are absolute, so a temporary
#: tree can never collide with the repository.
_TEXT_CACHE: dict[tuple[str, str], list[tuple[str, str]]] = {}

#: The service injectors' output, once per (preset, render handed to them) for
#: the whole process. Each run scaffolds a project and parses every service
#: template, which is most of what a union costs, and the test suite builds a
#: fresh guard per negative control. The key is the injectors' entire input —
#: the preset names the resolved profile, and ``repr`` of the render spells
#: the ``config.yml`` laid out for them — so a doctored render is a different
#: key, never a stale hit. Callers get a deep copy, so no guard's edits reach
#: another's. The application deployment's render also reads that deployment's
#: files, so its key adds their digest (:func:`deployment_digest`).
_INJECTED_CACHE: dict[tuple[str, ...], dict[str, Any]] = {}


@dataclass
class Failure:
    """One guard failure, tagged with the mode that produced it."""

    mode: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.mode}] {self.detail}"


@dataclass
class Result:
    """Outcome of a guard run."""

    failures: list[Failure] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def walk_paths(node: Any, prefix: str = "") -> Iterator[str]:
    """Yield every dotted path in a nested mapping, parents included."""
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path
            yield from walk_paths(value, path)


def _prose_strings(node: Any, path: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], str]]:
    """Every string scalar under ``node`` with its dotted path, patterns skipped."""
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, dict):
        for key, value in node.items():
            if key not in PATTERN_FIELDS:
                yield from _prose_strings(value, (*path, str(key)))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _prose_strings(value, (*path, str(index)))


_ABSENT = object()


def dotted_value(node: Any, dotted: str) -> Any:
    """The mirror of :func:`walk_paths`: the value at the path it would yield."""
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return _ABSENT
        node = node[part]
    return node


def prefixes(dotted: str) -> list[str]:
    """``a.b.c`` -> ``[a, a.b, a.b.c]``."""
    parts = dotted.split(".")
    return [".".join(parts[: i + 1]) for i in range(len(parts))]


def preset_id(rel_path: str) -> str:
    """``.../presets/hello-world.yml`` -> ``hello-world``."""
    return Path(rel_path).stem


def deep_merge(base: dict[str, Any], over: Any) -> dict[str, Any]:
    """*over* laid on *base*, mappings merged and everything else replaced."""
    merged = dict(base)
    if not isinstance(over, dict):
        return merged
    for key, value in over.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def deployment_digest(root: Path) -> str:
    """The digest of every file a deployment holds, each with its relative path."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def family_spelling(path: str, families: dict[str, str]) -> str:
    """*path* with each instance name replaced by its family's word.

    ``families`` maps a parent path to the word for its children, parents of an
    earlier entry's word allowed, so ``apps.gauge.approval.gauge_set.prompt``
    reads ``apps.<app>.approval.<tool>.prompt``.
    """
    parts = path.split(".")
    for parent, word in families.items():
        head = parent.split(".")
        if parts[: len(head)] == head and len(parts) > len(head):
            parts[len(head)] = word
    return ".".join(parts)


class ConfigKeyGuard:
    """Executes one manifest against one tree."""

    def __init__(self, repo_root: Path, manifest: dict[str, Any]) -> None:
        self.root = Path(repo_root)
        self.manifest = manifest
        self.result = Result()
        self._joined: dict[str, str] = {}
        self._union: dict[str, set[str]] | None = None
        self._rendered: dict[str, list[dict[str, Any]]] | None = None
        self._stated: dict[str, dict[str, Any]] | None = None
        self._apps: dict[str, tuple[Any, dict[str, Any]]] | None = None
        self._presets: dict[str, tuple[Any, dict[str, Any]]] | None = None

    # ── plumbing ────────────────────────────────────────────────────────

    def fail(self, mode: str, detail: str) -> None:
        self.result.failures.append(Failure(mode, detail))

    def note(self, text: str) -> None:
        self.result.notes.append(text)

    @property
    def exclude_dirs(self) -> set[str]:
        rules = self.manifest.get("scan_rules") or {}
        return set(rules.get("exclude_dirs") or ["__pycache__"])

    def texts(self, rel_root: str) -> list[tuple[str, str]]:
        """(relative path, contents) for every readable file under *rel_root*.

        Cached per root: the evidence scan alone asks ~120 questions of the
        same 22 MB of source, and re-reading it per question is the difference
        between a two-second run and a two-minute one.
        """
        cache_key = (str(self.root), rel_root)
        if cache_key in _TEXT_CACHE:
            return _TEXT_CACHE[cache_key]
        base = self.root / rel_root
        out: list[tuple[str, str]] = []
        if base.is_dir():
            excluded = self.exclude_dirs
            entries = [self.root / rel for rel in UPGRADE_ENTRY_DIRS]
            for path in sorted(base.rglob("*")):
                if not path.is_file() or any(part in excluded for part in path.parts):
                    continue
                if any(path.is_relative_to(directory) for directory in entries):
                    continue
                if path.name == MANIFEST_FILENAME:
                    continue  # the ledger is not source; see MANIFEST_FILENAME
                try:
                    out.append((str(path.relative_to(self.root)), path.read_text(errors="ignore")))
                except OSError:
                    continue
        elif base.is_file():
            out.append((rel_root, base.read_text(errors="ignore")))
        _TEXT_CACHE[cache_key] = out
        return out

    def joined(self, rel_root: str) -> str:
        if rel_root not in self._joined:
            self._joined[rel_root] = _SEP.join(text for _, text in self.texts(rel_root))
        return self._joined[rel_root]

    @staticmethod
    def site_roots(site: dict[str, Any]) -> list[str]:
        """An orphan site's scan roots — ``root`` is one path or a list.

        A site grows a second root when the code it guards moves to another
        tree (the connectors extraction moved the config loader out of
        src/osprey/utils, leaving a shim the regex can never match). Every
        root is scanned on the branch; the back-test SUMS hits across roots,
        because a root newer than the baseline commit had nothing to match.
        """
        root = site["root"]
        return list(root) if isinstance(root, list) else [root]

    @staticmethod
    def count_matches(pattern: str, text: str) -> int:
        return len(re.findall(pattern, text, re.MULTILINE))

    @staticmethod
    def has_match(pattern: str, text: str) -> bool:
        return re.search(pattern, text, re.MULTILINE) is not None

    def git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=self.root, capture_output=True, text=True, check=False
        )

    # ── rendering ───────────────────────────────────────────────────────

    @property
    def framework_template(self) -> str:
        return self.manifest["render_contexts"]["framework_template"]

    @property
    def preset_rels(self) -> list[str]:
        return list(self.manifest["render_contexts"]["presets"])

    @property
    def app_rels(self) -> list[str]:
        """Every shared login file the ``render_contexts.shared`` globs name, sorted."""
        found: set[str] = set()
        for pattern in self.manifest["render_contexts"].get("shared") or []:
            found.update(path.relative_to(self.root).as_posix() for path in self.root.glob(pattern))
        return sorted(found)

    @property
    def app_host(self) -> str:
        """The root preset every shared login is composed over (``render_contexts.host``)."""
        return self.manifest["render_contexts"]["host"]

    def framework_base(self) -> dict[str, Any]:
        """The context every framework render starts from.

        Three values are computed rather than spelled in the manifest, because
        each has exactly one home in the tree and a copy here would be the
        silent one when they diverge: ``osprey_ports`` comes from the layout
        (the default base is the right one — these renders carry no
        ``deployment.port_base``, and a real build derives the mapping from the
        base it resolved), ``builtin_panels`` from the panel registry, and
        ``provider_catalog`` from ``providers.yml``, which is the template's
        only source for ``api.providers``.
        """
        from osprey.port_layout import DEFAULT_PORT_BASE, layout_ports
        from osprey.profiles.providers import load_provider_catalog
        from osprey.profiles.web_panels import BUILTIN_PANELS

        base = dict(self.manifest["render_contexts"].get("base") or {})
        base.setdefault("osprey_ports", layout_ports(DEFAULT_PORT_BASE))
        base.setdefault("builtin_panels", sorted(BUILTIN_PANELS))
        base.setdefault("provider_catalog", load_provider_catalog(self.root).entries)
        return base

    def contexts(self) -> list[dict[str, Any]]:
        """The framework render matrix: base context × every matrix cell.

        The cells are the template's own remaining branches — the three
        channel-finder pipeline modes, the ARIEL gate, and the web block's
        three switches. ``_enable_flags`` is imported rather than spelled so the
        mode → flag mapping cannot drift from the one the build applies.
        """
        from osprey.cli.templates.manager import _enable_flags

        base = self.framework_base()
        matrix = self.manifest["render_contexts"].get("matrix") or {}
        out = []
        for mode in matrix.get("channel_finder_mode", [None]):
            for ariel_on in matrix.get("ariel_server_on", [True]):
                for selection in matrix.get("web_selection", [{}]):
                    ctx = dict(base)
                    if mode:
                        ctx["channel_finder_mode"] = mode
                        ctx["default_pipeline"] = mode
                        ctx.update(_enable_flags(mode))
                    ctx["ariel_server_on"] = ariel_on
                    ctx["selected_web_panels"] = self._selected_panels(base, selection)
                    ctx["default_panel"] = selection.get("default_panel")
                    ctx["panel_presets"] = selection.get("panel_presets")
                    out.append(ctx)
        return out

    @staticmethod
    def _selected_panels(base: dict[str, Any], selection: dict[str, Any]) -> list[str]:
        """A ``web_selection`` cell's panel list; ``all`` means the registry."""
        panels = selection.get("panels")
        if panels == "all":
            return list(base["builtin_panels"])
        return list(panels or [])

    def _jinja_env(self):
        import jinja2

        rc = self.manifest["render_contexts"]
        undefined = getattr(jinja2, rc.get("undefined") or "ChainableUndefined")
        return jinja2.Environment(
            loader=jinja2.FileSystemLoader(
                [str(self.root), str(self.root / "src/osprey/templates")]
            ),
            undefined=undefined,
            keep_trailing_newline=True,
        )

    def framework_renders(self) -> list[dict[str, Any]]:
        """The framework template parsed once per matrix cell."""
        env = self._jinja_env()
        template = env.get_template(self.framework_template)
        return [yaml.safe_load(template.render(**ctx)) or {} for ctx in self.contexts()]

    def resolved_presets(self) -> dict[str, tuple[Any, dict[str, Any]]]:
        """preset id -> (resolved profile, its ``config:`` as a nested mapping).

        Resolved through the real resolver, so a render-bearing preset is read
        exactly as ``osprey build`` reads it, and the ``config:`` block arrives
        in whatever mix of dotted and nested spellings the file uses.

        :func:`layout_port_fill` is applied for the same reason the build
        applies it: a preset deliberately spells no host port, so without the
        fill the union would be missing every ``services.*`` port key that a
        real render carries — and the manifest entries for them would read as
        rot.

        Cached on the guard like :meth:`resolved_apps`: :meth:`render_one`
        reads it once per preset, and the union calls it once per preset again.
        """
        if self._presets is not None:
            return self._presets
        from osprey.cli.build_profile_resolve import resolve_build_profile

        out: dict[str, tuple[Any, dict[str, Any]]] = {}
        for rel in self.preset_rels:
            name = preset_id(rel)
            profile, _preset_dir = resolve_build_profile(None, name)
            out[name] = (profile, self._port_filled_config(profile))
        self._presets = out
        return out

    @staticmethod
    def _port_filled_config(profile: Any) -> dict[str, Any]:
        """A profile's ``config:`` as a nested mapping, its layout ports filled."""
        from osprey.cli.build_profile_archiver import _expand_dotted
        from osprey.cli.build_profile_ports import layout_port_fill
        from osprey.port_layout import DEFAULT_PORT_BASE

        overlay = dict(profile.config)
        for key, port in layout_port_fill(overlay, DEFAULT_PORT_BASE).items():
            overlay.setdefault(key, port)
        return _expand_dotted(overlay)

    def stated_presets(self) -> dict[str, dict[str, Any]]:
        """preset id -> its ``config:`` as the operator wrote it, as a nested mapping.

        This is the operator's own document, so :func:`layout_port_fill` is
        deliberately NOT applied: a port the layout fills is the same at every
        preset for the same base and is written by no preset, so comparing it
        would prove nothing. The fill belongs to the union, which answers
        presence questions.

        :func:`resolve_build_profile` reads the presets from the installed
        package, not from ``self.root``, so a negative control doctors this
        cache rather than a copied tree.
        """
        if self._stated is not None:
            return self._stated
        from osprey.cli.build_profile_archiver import _expand_dotted

        self._stated = {
            name: _expand_dotted(dict(profile.config))
            for name, (profile, _filled) in self.resolved_presets().items()
        }
        return self._stated

    def resolved_apps(self) -> dict[str, tuple[Any, dict[str, Any]]]:
        """login name -> (composed profile, its composed ``config:`` as a nested mapping).

        Each shared login is composed the way ``osprey build`` composes
        ``tiers/<name>.yml`` named by ``shared:``: a scratch deployment whose
        ``profile.yml`` extends the host preset and lists the login under
        ``modules.web_terminals.shared``, with the login file copied beside it
        under ``tiers/``. The composed ``config:`` is the host's facts with the
        login's own ``config:`` over them and every write switch pinned off, so
        a key only a shared login states (a server switch the host leaves at
        its default, the title-bar picker) is written here and nowhere else.
        :func:`layout_port_fill` is applied as for a root preset.

        The login files are read from ``self.root``; the host preset, like
        every root preset, from the installed package.
        """
        if self._apps is not None:
            return self._apps
        import shutil

        from osprey.cli.build_profile_resolve import resolve_build_profile
        from osprey.utils.workspace import TIERS_DIRNAME

        host = preset_id(self.app_host)
        roots = {preset_id(rel) for rel in self.preset_rels}
        if host not in roots:
            raise ValueError(
                f"render_contexts.host {self.app_host} is not one of render_contexts.presets"
            )
        out: dict[str, tuple[Any, dict[str, Any]]] = {}
        with tempfile.TemporaryDirectory() as scratch:
            repo = Path(scratch)
            (repo / "data").mkdir()
            shared = [preset_id(rel) for rel in self.app_rels]
            (repo / "profile.yml").write_text(
                yaml.safe_dump(
                    {
                        "extends": host,
                        "config": {"modules.web_terminals.shared": shared},
                    }
                )
            )
            (repo / TIERS_DIRNAME).mkdir()
            for rel in self.app_rels:
                name = preset_id(rel)
                if name in roots:
                    raise ValueError(f"shared login {rel} shares its name with a root preset")
                target = repo / TIERS_DIRNAME / Path(rel).name
                shutil.copyfile(self.root / rel, target)
                profile, _root = resolve_build_profile(target, None)
                out[name] = (profile, self._port_filled_config(profile))
        self._apps = out
        return out

    def rendered(self) -> dict[str, list[dict[str, Any]]]:
        """source -> the configs it contributes to the union.

        Three kinds of source. ``framework`` is the framework template once per
        matrix cell. Each root preset is its resolved ``config:`` block — the
        half of a rendered config the operator owns, which no template renders.
        Each shared login is its ``config:`` composed over the host preset
        (:meth:`resolved_apps`), under the login's own name.
        """
        if self._rendered is not None:
            return self._rendered
        out: dict[str, list[dict[str, Any]]] = {FRAMEWORK_SOURCE: self.framework_renders()}
        for name, (_profile, config) in self.resolved_presets().items():
            out[name] = [config]
        for name, (_profile, config) in self.resolved_apps().items():
            out[name] = [config]
        self._rendered = out
        return out

    def injected_render(self, name: str) -> dict[str, Any]:
        """One preset's config as its deploying build writes it.

        The third kind of source. The service injectors write into
        ``services.<name>`` what no template and no preset spells — a bluesky
        lane's port and plan keys, the dispatch pair's worker knobs, the
        archiver store's connection — so a union of the first two would never
        see those keys, and a row for one of them could rot or never be
        written. Here the preset's own render (:meth:`render_one`) is laid
        into a scratch project and every injector runs over it exactly as
        ``osprey build`` runs them for a deploying profile, so an injected key
        with no row is ``unmapped-key`` like any other.

        The union takes only what the injectors ADD (:meth:`injected_paths`);
        the rest of this render is the preset's own, already in the union under
        the preset's name.

        The injectors are the costliest step of a render, and their answer is
        determined by the preset and the render handed to them, so it is kept
        for the process under exactly that pair (see :data:`_INJECTED_CACHE`).
        """
        from dataclasses import replace

        from osprey.cli.build_cmd import _inject_services
        from osprey.cli.build_profile_resolve import resolve_build_profile

        own = self.render_one(name)
        cache_key = (name, repr(own))
        if cache_key not in _INJECTED_CACHE:
            profile, preset_dir = resolve_build_profile(None, name)
            with tempfile.TemporaryDirectory() as scratch:
                project = Path(scratch)
                (project / "config.yml").write_text(yaml.safe_dump(own))
                _inject_services(replace(profile, deploy_services=True), preset_dir, project)
                _INJECTED_CACHE[cache_key] = (
                    yaml.safe_load((project / "config.yml").read_text()) or {}
                )
        return copy.deepcopy(_INJECTED_CACHE[cache_key])

    def injected_paths(self, name: str) -> set[str]:
        """The dotted paths the service injectors add to one preset's render.

        Kept under a source name of its own (``<preset>+injectors``), so that
        parity — a claim about the operator's document — and the branch
        self-test — a claim about the framework template — never count them.
        """
        before = set(walk_paths(self.render_one(name)))
        return set(walk_paths(self.injected_render(name))) - before

    def application_render(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """The fixture deployment's config before and after its applications project.

        The build's own steps in the build's own order: the services half through
        :func:`~osprey.cli.build_cmd._inject_services`, then the root login's half
        through ``project_app_login``, its servers persisted and its panels told
        they show. Kept for the process under the render handed in and the
        deployment's files, since the injectors read ``app.yml`` as well as the
        render (see :data:`_INJECTED_CACHE`).
        """
        from dataclasses import replace

        from osprey.apps.loader import ROOT_LOGIN, check_deployment
        from osprey.cli.build_cmd import (
            _inject_services,
            _persist_mcp_servers,
            project_app_login,
        )
        from osprey.cli.build_profile_panels import apply_panel_selection, panel_selection_overrides
        from osprey.cli.build_profile_resolve import resolve_build_profile

        root = self.root / self.manifest["render_contexts"]["application_deployment"]["root"]
        profile, _root = resolve_build_profile(root / ROOT_LOGIN, None)
        own = deep_merge(self._framework_render(profile), self._port_filled_config(profile))
        cache_key = (APPLICATION_SOURCE, repr(own), deployment_digest(root))
        if cache_key not in _INJECTED_CACHE:
            applications = check_deployment(root)

            def read(config: Path) -> dict[str, Any]:
                return yaml.safe_load(config.read_text()) or {}

            with tempfile.TemporaryDirectory() as scratch:
                project = Path(scratch)
                config = project / "config.yml"
                config.write_text(yaml.safe_dump(own))
                _inject_services(
                    replace(profile, deploy_services=True),
                    root,
                    project,
                    app_manifests=applications.manifests,
                )
                panels, servers = project_app_login(
                    project,
                    applications.manifests,
                    read(config),
                    applications.selections[ROOT_LOGIN],
                )
                _persist_mcp_servers(project, servers)
                apply_panel_selection(
                    config,
                    panel_selection_overrides([*(profile.web_panels or ()), *panels], read(config)),
                )
                _INJECTED_CACHE[cache_key] = read(config)
        return own, copy.deepcopy(_INJECTED_CACHE[cache_key])

    def application_paths(self) -> set[str]:
        """The paths the fixture deployment's applications add, in family spelling.

        Spelled by family in the union itself, so one row describes a key of every
        application, and that row is rendered or not like any other.
        """
        families = self.manifest["render_contexts"]["application_deployment"]["families"]
        own, render = self.application_render()
        return {
            family_spelling(path, families)
            for path in set(walk_paths(render)) - set(walk_paths(own))
        }

    def union(self) -> dict[str, set[str]]:
        """Every rendered dotted path -> the sources that carry it."""
        if self._union is not None:
            return self._union
        merged: dict[str, set[str]] = {}
        for name, configs in self.rendered().items():
            for cfg in configs:
                for path in walk_paths(cfg):
                    merged.setdefault(path, set()).add(name)
        for name in self.resolved_presets():
            for path in self.injected_paths(name):
                merged.setdefault(path, set()).add(f"{name}{INJECTED_SUFFIX}")
        for path in self.application_paths():
            merged.setdefault(path, set()).add(APPLICATION_SOURCE)
        self._union = merged
        return merged

    def _preset_context(self, profile: Any) -> dict[str, Any]:
        """The framework-render context a build of *profile* would use."""
        from osprey.cli.build_cmd import _ariel_server_enabled
        from osprey.cli.templates.manager import _enable_flags

        ctx = self.framework_base()
        ctx["default_provider"] = profile.provider
        ctx["default_model"] = profile.model
        mode = profile.channel_finder_mode
        if mode:
            ctx["channel_finder_mode"] = mode
            ctx["default_pipeline"] = mode
            ctx.update(_enable_flags(mode))
        ctx["default_panel"] = profile.default_panel
        ctx["panel_presets"] = profile.panel_presets
        ctx["selected_web_panels"] = list(profile.web_panels or [])
        ctx["ariel_server_on"] = _ariel_server_enabled(profile)
        return ctx

    def _framework_render(self, profile: Any) -> dict[str, Any]:
        """The framework template rendered from *profile*'s fields."""
        template = self._jinja_env().get_template(self.framework_template)
        return yaml.safe_load(template.render(**self._preset_context(profile))) or {}

    def render_one(self, name: str) -> dict[str, Any]:
        """One source's config, in the shape a build of it writes.

        For a preset that is the framework render made from ITS fields with its
        own ``config:`` over the top — deliberately more than the preset's
        contribution to the union, because the caller
        (:meth:`governed_tools`) hands the result to ``resolve_servers``, which
        reads ``channel_finder.pipeline_mode``: a derived key that lives on the
        framework side. Reading the ``config:`` block alone would resolve every
        preset's servers against a pipeline mode of ``None``.

        For a shared login it is the host's framework render, host config and
        login config: the composed profile carries the host's fields except the
        ones the login file owns (its channel-finder mode, panels and lists), and
        its composed ``config:`` is the host's facts with the login's over them —
        the render a build of ``tiers/<name>.yml`` writes.
        """
        if name == FRAMEWORK_SOURCE:
            env = self._jinja_env()
            ctx = self.contexts()[0]
            return yaml.safe_load(env.get_template(self.framework_template).render(**ctx)) or {}
        resolved = {**self.resolved_presets(), **self.resolved_apps()}
        if name not in resolved:
            raise KeyError(f"no preset or app named {name!r} in the manifest")
        profile, config = resolved[name]
        return deep_merge(self._framework_render(profile), config)

    # ── failure mode 1: unmapped rendered key ───────────────────────────

    def data_map_prefixes(self) -> set[str]:
        """Keys whose leaves are user-extensible data, not schema.

        A path below one of these is deliberately unenumerated: provider names,
        render names, per-user subtrees and named panel layouts are all things
        a deployment invents, so demanding a manifest entry for each would
        demand one for data the shipped presets happen to carry.
        """
        return {
            key
            for key, spec in self.manifest["keys"].items()
            if isinstance(spec, dict) and spec.get("data-map")
        }

    @staticmethod
    def family_path(path: str) -> str:
        """*path* with an instance's service key replaced by its family's.

        A second plan lane (``services.bluesky_va.port``) renders off the
        bluesky template, so it is described by the ``services.bluesky.*``
        rows rather than by rows of its own — the rule
        ``notes.service_instance_families`` states, applied by the same
        :func:`~osprey.cli.build_profile_load.service_family` the profile
        parser closes the block with.
        """
        from osprey.cli.build_profile_load import service_family

        parts = path.split(".")
        if len(parts) < 2 or parts[0] != "services":
            return path
        return ".".join([parts[0], service_family(parts[1]), *parts[2:]])

    def check_unmapped_keys(self) -> None:
        mapped = set(self.manifest["keys"])
        data_maps = self.data_map_prefixes()
        for rendered_path in sorted(self.union()):
            path = self.family_path(rendered_path)
            if path in mapped or any(path.startswith(f"{prefix}.") for prefix in data_maps):
                continue
            self.fail(
                "unmapped-key",
                f"{rendered_path} is rendered by {sorted(self.union()[rendered_path])} "
                "but has no manifest entry",
            )

    # ── failure mode 2: phantom manifest key ────────────────────────────

    def check_phantom_keys(self) -> None:
        """A manifest entry no source carries any more — manifest rot.

        ``rendered: false`` is the escape, and it says something specific: the
        key has a real reader and a real spelling, but nothing in the shipped
        configuration writes it — it is documented as a commented example in a
        preset, injected by the build from another declaration, or authored per
        facility. It is not a way to keep a dead key in the manifest.

        The flag is read in BOTH directions, and the mirror arm is the one that
        matters. Skipping the flag only when the key is absent makes it a
        one-way escape: a key that later starts being rendered keeps a marking
        that says nothing renders it, and the prose beside it goes on describing
        a commented example while a preset ships the key live. That is manifest
        rot in exactly the direction this check exists to catch, and it is the
        silent direction — nothing else in the guard reads the flag.
        """
        union = self.union()
        for key, spec in self.manifest["keys"].items():
            flagged = isinstance(spec, dict) and spec.get("rendered") is False
            if key in union:
                if flagged:
                    self.fail(
                        "phantom-key",
                        f"{key} is marked rendered: false but {sorted(union[key])} renders it: "
                        f"drop the flag and say what ships it",
                    )
                continue
            if flagged:
                continue
            self.fail("phantom-key", f"{key} is in the manifest but nothing renders it")

    # ── failure mode 3: evidence ────────────────────────────────────────

    def check_evidence(self) -> None:
        text = "\n".join(self.joined(root) for root in EVIDENCE_ROOTS)
        for key, spec in self.manifest["keys"].items():
            if not isinstance(spec, dict):
                continue
            pattern = spec.get("evidence")
            if pattern is None:
                continue
            if not self.has_match(pattern, text):
                self.fail(
                    "evidence",
                    f"evidence for {key} no longer matches under {' or '.join(EVIDENCE_ROOTS)}: {pattern}",
                )

    def check_covered_by_chains(self) -> None:
        """Every ``covered-by`` must terminate at a real disposition."""
        keys = self.manifest["keys"]

        def terminus(key: str, seen: set[str]) -> str | None:
            if key in seen:
                return f"covered-by cycle at {key}"
            seen.add(key)
            spec = keys.get(key)
            if spec is None:
                return f"covered-by names {key}, which is not in the manifest"
            if not isinstance(spec, dict):
                return f"{key} has a malformed entry"
            if spec.get("evidence") or spec.get("data-map") or spec.get("forward-declared"):
                return None
            parent = spec.get("covered-by")
            if not parent:
                return f"{key} carries no disposition"
            return terminus(parent, seen)

        for key in keys:
            problem = terminus(key, set())
            if problem:
                self.fail("evidence", f"chain for {key}: {problem}")

    def check_defaults(self) -> None:
        """Every key states what a reader sees when the profile omits it.

        The presets are the operator-facing document now, so a key's *value* is
        visible but the answer to "what happens if I delete this line" is not.
        That answer lives in the reader, and this column is where it is written
        down — ``osprey config --defaults`` renders it, so the literals have to
        be YAML values that round-trip, not prose about them.

        Three claims:

        1. every ``keys`` entry carries ``default:`` — a column with holes in
           it is one that gets read as "this key has no default" instead of
           "nobody looked";
        2. ``default: required`` is spelled on exactly the posture floor plus
           ``facility_knowledge.bundle_path``. Both directions matter. A key
           that drops out of the floor while keeping ``required`` documents a
           refusal that no longer happens, and a floor key that loses
           ``required`` invites a fallback to be invented for something the
           build refuses to guess at;
        3. ``derived``, ``no-fallback`` and ``required`` carry a
           ``default_note:``, a literal carries none, and a near-miss spelling
           of a sentinel (``no_fallback``, ``Derived``) is refused rather than
           waved through as the literal string it technically is.
        """
        keys = self.manifest["keys"]
        for key, spec in keys.items():
            if not isinstance(spec, dict):
                self.fail("default", f"{key} has a malformed entry and so no default")
                continue
            if "default" not in spec:
                self.fail("default", f"{key} states no default: what does a reader see without it?")
                continue
            value = spec["default"]
            meant = sentinel_lookalike(value)
            if meant is not None:
                self.fail(
                    "default",
                    f"{key} spells its default {value!r}, which is read as a literal but "
                    f"means {meant!r} — spell the sentinel exactly",
                )
                continue
            needs_note = isinstance(value, str) and value in DEFAULT_SENTINELS_NEEDING_NOTE
            has_note = bool(str(spec.get("default_note") or "").strip())
            if needs_note and not has_note:
                self.fail(
                    "default",
                    f"{key} is {value!r} but carries no default_note naming the "
                    f"derivation, the consequence, or the values it accepts",
                )
            elif has_note and not needs_note:
                # A note on a literal reads as an excuse for it. The literal is
                # the whole answer, or it is the wrong sentinel.
                self.fail(
                    "default",
                    f"{key} carries a default_note but its default is the literal "
                    f"{value!r}; a note belongs only on "
                    f"{sorted(DEFAULT_SENTINELS_NEEDING_NOTE)}",
                )

        declared = {
            key
            for key, spec in keys.items()
            if isinstance(spec, dict) and spec.get("default") == "required"
        }
        for key in sorted(declared - REQUIRED_DEFAULT_KEYS):
            self.fail(
                "default",
                f"{key} is marked 'default: required' but is not a posture-floor key — "
                f"record the reader's fallback instead",
            )
        for key in sorted(REQUIRED_DEFAULT_KEYS - declared):
            spec = keys.get(key)
            if spec is None:
                self.fail("default", f"posture-floor key {key} has no manifest entry at all")
                continue
            self.fail(
                "default",
                f"{key} is a posture-floor key but its default is "
                f"{spec.get('default')!r}, not 'required'",
            )

    # ── failure mode 12: path decision ──────────────────────────────────

    def path_selection(self, key: str, spec: dict[str, Any], is_path_shaped: Any) -> str | None:
        """Why *key* must carry a ``path:`` decision, or ``None`` when it need not."""
        token = path_token(key)
        if token is not None:
            return f"names a path-like word ({token!r})"
        if any(is_path_shaped(s) for s in stated_strings(spec.get("default"))):
            return f"has a path-shaped default ({spec.get('default')!r})"
        configs = [*self.stated_presets().items()]
        configs += [(name, cfg) for name, (_profile, cfg) in self.resolved_apps().items()]
        for source, config in configs:
            value = dotted_value(config, key)
            strings = stated_strings(value, into_mappings=bool(spec.get("data-map")))
            shaped = [s for s in strings if is_path_shaped(s)]
            if shaped:
                return f"is stated with a path-shaped value by {source} ({shaped[0]!r})"
        return None

    def check_path_decisions(self) -> None:
        """Every key that may name a path says whether the build protects it.

        The build writes the paths a profile names into the deployment's
        protected-path list from one table
        (:data:`osprey.cli.build_protected_paths.CONFIG_PATH_KEYS`), and the
        python executor refuses agent code that writes there. A key that names
        a path and appears in no table is neither protected nor known to be
        harmless, so a key is held to a decision when its last segment carries
        a path-like word, when its default or a shipped value is path-shaped,
        or when the build's table names it:

        * ``path: protect`` — the build protects what it names;
        * ``path: {exempt: <reason>}`` — it needs no protection, and why.

        The keys marked ``protect`` are exactly the build's table, both ways:
        a mark the build does not act on promises a protection nobody gives,
        and a table row no entry marks is a protection the ledger hides.
        """
        from osprey.cli.build_protected_paths import CONFIG_PATH_KEYS, is_path_shaped

        rows = [row.key for row in CONFIG_PATH_KEYS]
        reasons = ", ".join(PATH_EXEMPT_REASONS)
        protected_rows: set[str] = set()
        for key, spec in self.manifest["keys"].items():
            if not isinstance(spec, dict):
                continue
            matched = [row for row in rows if emitter_row_matches(row, key)]
            decision = spec.get("path")
            if decision is None:
                why = (
                    f"is in the build's protected-path table ({matched[0]})"
                    if matched
                    else self.path_selection(key, spec, is_path_shaped)
                )
                if why is not None:
                    self.fail(
                        "path-decision",
                        f"{key} {why} but carries no path decision: mark it `path: protect` "
                        f"(with a row in build_protected_paths.CONFIG_PATH_KEYS) or "
                        f"`path: {{exempt: <reason>}}` saying why agent code may write "
                        f"there ({reasons}, or your own words)",
                    )
                continue
            exempt = decision.get("exempt") if isinstance(decision, dict) else None
            well_formed = decision == "protect" or (
                isinstance(decision, dict)
                and set(decision) == {"exempt"}
                and isinstance(exempt, str)
                and exempt.strip()
            )
            if not well_formed:
                self.fail(
                    "path-decision",
                    f"{key} spells its path decision {decision!r}: write `path: protect` "
                    f"or `path: {{exempt: <reason>}}` with a non-empty reason",
                )
                continue
            if decision == "protect":
                if not matched:
                    self.fail(
                        "path-decision",
                        f"{key} is marked `path: protect` but the build protects no such "
                        f"key: add its row to build_protected_paths.CONFIG_PATH_KEYS, or "
                        f"mark it `path: {{exempt: <reason>}}`",
                    )
                protected_rows.update(matched)
            elif matched:
                self.fail(
                    "path-decision",
                    f"{key} is exempt ({exempt}) but the build protects it as "
                    f"{matched[0]}: mark it `path: protect`, or drop the build's row",
                )
        for row in rows:
            if row not in protected_rows:
                self.fail(
                    "path-decision",
                    f"the build protects {row} but no manifest entry spelling it is marked "
                    f"`path: protect`: add one (rendered: false when nothing ships it)",
                )

    def check_evidence_vacuity(self) -> None:
        """A bare-word regex matching too many files proves nothing.

        Only literal patterns are measured: anything carrying regex syntax is
        an anchored fragment of a real reader by construction.
        """
        literals = {
            key: spec["evidence"]
            for key, spec in self.manifest["keys"].items()
            if isinstance(spec, dict)
            and isinstance(spec.get("evidence"), str)
            and not re.search(r"[\\()\[\]{}|^$*+?]", spec["evidence"])
        }
        if not literals:
            return
        counts = dict.fromkeys(literals, 0)
        for _path, text in (pair for root in EVIDENCE_ROOTS for pair in self.texts(root)):
            for key, word in literals.items():
                if word in text:
                    counts[key] += 1
        for key, word in literals.items():
            if counts[key] > EVIDENCE_VACUITY_MAX_FILES:
                self.fail(
                    "evidence",
                    f"vacuous evidence for {key}: {word!r} appears in {counts[key]} files "
                    f"(limit {EVIDENCE_VACUITY_MAX_FILES}) — it would stay green without its reader",
                )

    # ── failure mode 4: resurrection ────────────────────────────────────

    def preset_texts(self) -> list[tuple[str, str]]:
        return [
            (Path(rel).name, text) for rel, text in self.texts(PRESET_DIR) if rel.endswith(".yml")
        ]

    def preset_paths(self) -> dict[str, set[str]]:
        """Dotted paths reachable through any preset's ``config:`` block."""
        out: dict[str, set[str]] = {}
        for name, text in self.preset_texts():
            data = yaml.safe_load(text) or {}
            config = data.get("config") or {}
            for dotted, value in config.items():
                for prefix in prefixes(str(dotted)):
                    out.setdefault(prefix, set()).add(name)
                for nested in walk_paths(value, str(dotted)):
                    out.setdefault(nested, set()).add(name)
        return out

    def commented_preset_overrides(self, key: str) -> list[str]:
        """Preset files carrying *key* as a commented dotted override.

        A retired key documented as a commented example is still a retired key
        put back in front of the operator, which is what ``system.facility_name``
        was before this branch removed it.
        """
        pattern = rf"^\s*#\s*{re.escape(key)}\s*:"
        return [name for name, text in self.preset_texts() if self.has_match(pattern, text)]

    def loader_default_paths(self) -> set[str]:
        """Paths the config loader synthesizes when the file omits them."""
        from osprey_connectors.config import ConfigBuilder

        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "config.yml"
            probe.write_text("project_name: config-key-guard-probe\n")
            builder = ConfigBuilder(str(probe), load_env=False)
        return set(walk_paths(builder.configurable))

    def check_deleted(self) -> None:
        union = self.union()
        presets = self.preset_paths()
        loader = self.loader_default_paths()
        for key in self.manifest["deleted"]:
            if key in union:
                self.fail(
                    "resurrection",
                    f"{key} is deleted but rendered again by {sorted(union[key])}",
                )
            if key in presets:
                self.fail(
                    "resurrection",
                    f"{key} is deleted but present as a preset config override in "
                    f"{sorted(presets[key])}",
                )
            commented = self.commented_preset_overrides(key)
            if commented:
                self.fail(
                    "resurrection",
                    f"{key} is deleted but documented as a commented preset override in "
                    f"{commented}",
                )
            if key in loader:
                self.fail(
                    "resurrection",
                    f"{key} is deleted but the config loader still synthesizes it as a default",
                )

    def check_orphan_sites(self) -> None:
        absent = [entry["path"] for entry in self.manifest.get("absent_paths") or []]
        for key, sites in self.manifest["orphan_sites"].items():
            for site in sites:
                pattern = site["regex"]
                for root in self.site_roots(site):
                    if any(root == path or root.startswith(f"{path}/") for path in absent):
                        continue  # check_absent_paths asserts this root holds nothing
                    if not (self.root / root).exists():
                        self.fail("orphan-site", f"root for {key} does not exist: {root}")
                        continue
                    hits = self.count_matches(pattern, self.joined(root))
                    if hits:
                        self.fail(
                            "orphan-site",
                            f"removed site for {key} matches {hits}x under {root}/: {pattern}",
                        )

    # ── failure mode 6: preset parity ───────────────────────────────────

    def check_parity(self) -> None:
        """Two separate claims about the root PRESETS.

        ``all-templates`` is presence in every root preset. ``same-value`` is one value
        among the presets that state the key. Neither implies the other:
        ``deployed_services`` and ``hooks.debug`` are present in every root
        preset with deliberately different values.

        Parity is a claim about the operator's document, so the framework
        template is deliberately not in the expected set: it renders the derived
        keys and nothing else, and requiring a preset key to appear there too
        would ask for the second home this branch removed. Conversely a derived
        key cannot be marked ``all-templates`` at all — no preset spells one.

        A ``same-value`` mark must compare something: a leaf at least two
        presets state. A derived key or a ``rendered: false`` key is stated by
        none, and a mark on a block would compare whole subtrees and hide the
        leaf that moved, so both are refused.
        """
        union = self.union()
        expected = {preset_id(rel) for rel in self.preset_rels}
        for key, spec in self.manifest["keys"].items():
            if not isinstance(spec, dict):
                continue
            if spec.get("all-templates"):
                present = union.get(key, set())
                missing = expected - present
                if missing:
                    self.fail(
                        "parity",
                        f"{key} is marked all-templates but is absent from {sorted(missing)}",
                    )
            if spec.get("same-value"):
                self._check_same_value(key)

    def _check_same_value(self, key: str) -> None:
        """Fail unless every preset that states *key* states one leaf value."""
        stated = {
            name: value
            for name, cfg in self.stated_presets().items()
            if (value := dotted_value(cfg, key)) is not _ABSENT
        }
        if len(stated) < 2:
            self.fail(
                "parity",
                f"{key} is marked same-value but {sorted(stated) or 'no preset'} states it, "
                "so the mark compares nothing",
            )
            return
        names = list(stated)
        if any(isinstance(value, dict) for value in stated.values()):
            self.fail(
                "parity",
                f"{key} is marked same-value but is a block in {sorted(names)}; mark its leaves",
            )
            return
        # A linear scan, because list values are unhashable; the type check
        # keeps ``1`` from matching ``True``.
        groups: list[tuple[Any, list[str]]] = []
        for name, value in stated.items():
            for seen, members in groups:
                if type(seen) is type(value) and seen == value:
                    members.append(name)
                    break
            else:
                groups.append((value, [name]))
        if len(groups) > 1:
            self.fail(
                "parity",
                f"{key} is marked same-value but the presets state "
                + "; ".join(f"{value!r} in {sorted(members)}" for value, members in groups),
            )

    # ── failure mode 7: panel-port markers ──────────────────────────────

    def panel_port_markers(self) -> dict[str, set[str]]:
        """Preset -> the panel-port NAMES its stanzas declare."""
        found: dict[str, set[str]] = {}
        for rel in self.preset_rels:
            path = self.root / rel
            if not path.is_file():
                self.fail("panel-port", f"preset missing: {rel}")
                continue
            found[rel] = set(PANEL_PORT_MARKER_RE.findall(path.read_text()))
        return found

    def check_panel_port_markers(self, registry_keys: set[str] | None = None) -> None:
        """Reconcile the stanza names against the web-server registry.

        Three claims, because a marker can drift in three directions: a stanza
        can name a panel that does not exist, a registered panel can go
        undocumented everywhere, and the reference preset can stop being the
        one place that documents all of them.
        """
        if registry_keys is None:
            from osprey.registry.web import FRAMEWORK_WEB_SERVERS

            registry_keys = set(FRAMEWORK_WEB_SERVERS)
        markers = self.panel_port_markers()
        if not markers:
            return

        for rel, names in markers.items():
            invented = sorted(names - registry_keys)
            if invented:
                self.fail(
                    "panel-port",
                    f"{rel} declares panel-port stanzas for {invented}, which are not "
                    f"FRAMEWORK_WEB_SERVERS entries",
                )

        documented: set[str] = set().union(*markers.values())
        undocumented = sorted(registry_keys - documented)
        if undocumented:
            self.fail(
                "panel-port",
                f"no preset carries a panel-port stanza for the registered "
                f"server(s) {undocumented}",
            )

        if not any(names >= registry_keys for names in markers.values()):
            self.fail(
                "panel-port",
                "no single preset documents the full panel-port set "
                f"{sorted(registry_keys)}; the reference preset is supposed to be the "
                f"one place an operator can see every panel port",
            )

    # ── manifest self-consistency ───────────────────────────────────────

    def check_manifest_layout(self) -> None:
        """A ``default:`` line belongs inside its entry, never below a comment.

        YAML binds a line that follows a comment block to whatever entry
        precedes the comment, so a stray ``default:`` reads correctly today and
        is one insertion away from reading wrong: an entry added between the
        comment and the stray line silently takes the default, and
        ``check_defaults`` then reports the wrong key as undefaulted. The fault
        is invisible in the parsed mapping, so this check reads the ledger as
        text.

        Any comment line counts, not only a ``# ── section`` header. The
        fragility is the comment standing between a line and its entry, not
        which kind of comment it is.
        """
        path = self.root / "src" / "osprey" / "profiles" / MANIFEST_FILENAME
        if not path.exists():
            self.fail(
                "layout",
                f"no manifest file at {path}: the guard executes that ledger, so its "
                f"absence is a fault rather than a check with nothing to read",
            )
            return
        comment: tuple[int, str] | None = None
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if re.match(r"^\s*#", line):
                comment = (number, line.strip())
            elif not line.strip():
                continue
            else:
                if comment is not None and re.match(r"^\s*default(_note)?:", line):
                    self.fail(
                        "layout",
                        f"line {number} ({line.strip()!r}) follows the comment on line "
                        f"{comment[0]} ({comment[1]!r}) instead of sitting inside its own "
                        f"entry; an entry inserted between the two would steal it",
                    )
                comment = None

    def check_preset_counts(self) -> None:
        """Manifest prose and the preset pages never count presets.

        ``render_contexts.presets`` and the preset files state how many presets
        ship; a number, or "both", in a note restates that fact and goes false
        when a preset is added or removed. Every string scalar is read except
        ``evidence`` and ``regex`` values, which are patterns, not prose. The
        files in ``PRESET_PROSE_FILES`` are read whole, so a count wrapped
        across a line break is still found; a missing file fails. A count
        inside a ``PRESET_COUNT_EXCEPTIONS`` phrase passes in the file it is
        declared in, and a phrase its file does not hold fails. A quantifier
        such as "every root preset" stays true and passes.
        """
        for path, text in _prose_strings(self.manifest, ()):
            match = PRESET_COUNT_RE.search(text)
            if match is not None:
                self.fail(
                    "preset-count",
                    f"{'.'.join(path)} counts presets ({match.group(0)!r}); the "
                    f"presets list in render_contexts.presets is the count's one home",
                )
        unused = {
            (rel, phrase) for rel, phrases in PRESET_COUNT_EXCEPTIONS.items() for phrase in phrases
        }
        for rel in PRESET_PROSE_FILES:
            page = self.root / rel
            if not page.is_file():
                self.fail("preset-count", f"{rel} is missing; the preset-count check reads it")
                unused -= {(rel, phrase) for phrase in PRESET_COUNT_EXCEPTIONS.get(rel, {})}
                continue
            text = page.read_text(encoding="utf-8")
            excused = []
            for phrase in PRESET_COUNT_EXCEPTIONS.get(rel, {}):
                for found in re.finditer(re.escape(phrase), text):
                    excused.append((found.start(), found.end()))
                    unused.discard((rel, phrase))
            for match in PRESET_COUNT_RE.finditer(text):
                if any(start <= match.start() and match.end() <= end for start, end in excused):
                    continue
                line = text.count("\n", 0, match.start()) + 1
                self.fail(
                    "preset-count",
                    f"{rel}:{line} counts presets ({match.group(0)!r}); the presets "
                    f"list in render_contexts.presets is the count's one home",
                )
        for rel, phrase in sorted(unused):
            self.fail(
                "preset-count",
                f"exception {phrase!r} is not in {rel}; drop it from "
                f"PRESET_COUNT_EXCEPTIONS[{rel!r}]",
            )

    def check_branch_self_test(self) -> None:
        """Each Jinja conditional branch must still be covered by the matrix.

        Every key below lives inside exactly one branch. If the matrix ever
        stops exercising a branch, the union quietly shrinks and every check
        built on it weakens without going red — so the discriminating keys are
        asserted directly.

        Presence is not enough, and the second arm is what makes the first one
        mean anything. A self-test key the PRESETS also spell stays in the union
        after the matrix stops rendering its branch, so the check would pass on
        the preset's copy and the shrunk matrix would go unnoticed — the exact
        silence this check exists to break. The framework template must
        therefore be the key's only author. Being under a ``DERIVED_KEYS``
        prefix is the usual reason a preset cannot supply one, but it is a
        property of today's presets rather than a rule, so the source set is
        checked instead of the prefix: ``web.panels.<id>.enabled`` is
        preset-spellable and framework-only only because no preset spells it.
        """
        union = self.union()
        for branch, key in (self.manifest["render_contexts"].get("self_test_keys") or {}).items():
            sources = union.get(key)
            if not sources:
                self.fail(
                    "branch-self-test",
                    f"the render matrix no longer covers the {branch} branch: "
                    f"{key} is absent from the union",
                )
            elif sources != {FRAMEWORK_SOURCE}:
                self.fail(
                    "branch-self-test",
                    f"the {branch} self-test key {key} must come from the framework template "
                    f"alone, or a preset spelling it would mask a branch the matrix stopped "
                    f"covering; the union has it from {sorted(sources)}",
                )

    def check_union_size(self) -> None:
        """The manifest's record of the union's size is an assertion.

        A count nothing checks is a count two branches can each re-derive
        against a different base, leaving a merged figure that agrees with
        neither while still reading as a fact. Recording no count at all is the
        same silence under another name, so it fails too: the field is not an
        opt-out.

        The failure prints the derived number first, which is the whole fix —
        one line in the manifest, nothing to re-run.
        """
        expected = self.manifest["render_contexts"].get("expected_union_size")
        actual = len(self.union())
        if expected == actual:
            self.note(f"rendered union: {actual} paths")
            return
        if expected is None:
            self.fail(
                "union-size",
                f"rendered union: {actual} paths, and the manifest records none — "
                f"write {actual} into render_contexts.expected_union_size",
            )
            return
        self.fail(
            "union-size",
            f"rendered union: {actual} paths, but the manifest records {expected} "
            f"(delta {actual - expected:+d}) — write {actual} into "
            f"render_contexts.expected_union_size",
        )

    def check_provider_shape(self) -> None:
        """``api.providers`` is shape-checked per provider, never enumerated.

        Shape: the required keys present, ``models`` a non-empty list of ids
        (when the manifest asks for the list form), and ``default_model`` one of
        them. Which ids a gateway serves is membership, and never checked.
        """
        spec = self.manifest["keys"].get("api.providers") or {}
        shape = spec.get("key-shape") or {}
        required = shape.get("required") or []
        wants_list = bool(shape.get("models-list"))
        for name, configs in self.rendered().items():
            for cfg in configs:
                providers = ((cfg.get("api") or {}).get("providers")) or {}
                for provider, block in providers.items():
                    block = block or {}
                    for field_name in required:
                        if field_name not in block:
                            self.fail(
                                "provider-shape",
                                f"{name}: provider {provider} is missing {field_name}",
                            )
                    if not wants_list:
                        continue
                    models = block.get("models")
                    if not isinstance(models, list) or not models:
                        self.fail(
                            "provider-shape",
                            f"{name}: provider {provider} models is not a non-empty list of ids",
                        )
                        continue
                    default = block.get("default_model")
                    if default is not None and default not in models:
                        self.fail(
                            "provider-shape",
                            f"{name}: provider {provider} default_model {default!r} "
                            f"is not in its models list",
                        )

    def governed_tools(self, name: str) -> set[str]:
        """Tools whose PreToolUse hook runs the approval script, for one app."""
        from osprey.registry.mcp import resolve_servers

        section = self.manifest["governed_sets"]["method"]
        marker = section["approval_hook_marker"]
        cfg = self.render_one(name)
        ctx: dict[str, Any] = {}
        if cfg.get("channel_finder"):
            ctx["channel_finder_pipeline"] = cfg["channel_finder"].get("pipeline_mode")
        tools: set[str] = set()
        for server in resolve_servers(cfg.get("claude_code") or {}, ctx):
            if not server.get("enabled"):
                continue
            for rule in server.get("hooks_pre") or []:
                commands = [hook.get("command", "") for hook in (rule.get("hooks") or [])]
                if not any(marker in command for command in commands):
                    continue
                # Matchers are single tokens and `_` is a word character, so a
                # naive identifier findall returns the whole matcher. Anchor on
                # the mcp__<server>__<tool> shape instead.
                tools.update(
                    re.findall(r"mcp__[A-Za-z0-9_-]+?__([A-Za-z0-9_]+)", rule.get("matcher", ""))
                )
        return tools

    def check_governed_sets(self) -> None:
        """Re-derive every exhaustive claim a shipped comment makes.

        An empty claims mapping fails: it would leave every shipped claim
        unchecked while the check reports nothing wrong.
        """
        section = self.manifest.get("governed_sets") or {}
        claims = section.get("claims") or {}
        if not claims:
            self.fail(
                "governed-set",
                "governed_sets.claims is empty, so no shipped governed-set claim is "
                "re-derived; record each claim with its tools",
            )
        for name, claim in claims.items():
            actual = self.governed_tools(name)
            if not actual:
                self.fail(
                    "governed-set",
                    f"{name}: extracted an EMPTY governed set — the matcher parser is broken, "
                    f"not the config",
                )
                continue
            expected = set(claim["tools"])
            if actual != expected:
                self.fail(
                    "governed-set",
                    f"{name}: the shipped comment claims {sorted(expected)} but the resolved "
                    f"servers govern {sorted(actual)}",
                )
        for name, tools in (section.get("reference_counts") or {}).items():
            if not isinstance(tools, list):
                continue
            actual = self.governed_tools(name)
            if actual != set(tools):
                self.fail(
                    "governed-set",
                    f"{name}: the approval-governed tool set moved from {sorted(tools)} "
                    f"to {sorted(actual)}",
                )

    def check_keeps(self) -> None:
        """Assets whose continued existence no grep gate protects."""
        for entry in self.manifest.get("keeps") or []:
            if not self.tracked_files(entry["path"]):
                self.fail(
                    "keeps",
                    f"load-bearing asset is gone: {entry['path']}",
                )

    def check_absent_paths(self) -> None:
        """Deletions only a path absence can assert.

        Absence is measured with ``git ls-files``, never ``Path.exists()``: a
        deleted package leaves a populated ``__pycache__/`` behind in any tree
        that ever imported it, so a filesystem check goes red on developer
        worktrees while CI stays green.
        """
        for entry in self.manifest.get("absent_paths") or []:
            tracked = self.tracked_files(entry["path"])
            if tracked:
                self.fail(
                    "absent-path",
                    f"{entry['path']} should be gone but still tracks {len(tracked)} files",
                )

    def tracked_files(self, rel_path: str) -> list[str]:
        proc = self.git("ls-files", "--", rel_path)
        return [line for line in proc.stdout.splitlines() if line.strip()]

    # ── back-test ───────────────────────────────────────────────────────

    def back_test(self, commit: str) -> None:
        """Prove every orphan regex is falsifiable against the merge-base.

        A regex matching zero times BOTH at the base and on the branch is a
        green light wired to nothing. Four of the manifest's first 22 were
        exactly that. Both sides are measured with this module's own matcher so
        the comparison cannot drift on engine semantics.

        The verdict needs only whether each side matches, which the engine
        answers at the first hit; the counts the failure prints are taken only
        for a regex that fails.
        """
        for key, sites in self.manifest["orphan_sites"].items():
            for site in sites:
                pattern = site["regex"]
                roots = self.site_roots(site)
                base_texts = [self._base_text(commit, root) for root in roots]
                branch_texts = [self.joined(root) for root in roots]
                if any(self.has_match(pattern, text) for text in base_texts) and not any(
                    self.has_match(pattern, text) for text in branch_texts
                ):
                    continue
                base_hits = sum(self.count_matches(pattern, text) for text in base_texts)
                branch_hits = sum(self.count_matches(pattern, text) for text in branch_texts)
                if base_hits < 1 or branch_hits != 0:
                    self.fail(
                        "back-test",
                        f"orphan regex for {key} matched {base_hits}x at {commit} and "
                        f"{branch_hits}x on the branch (needs >=1 and 0) — it cannot fail: "
                        f"{pattern}",
                    )
        for entry in self.manifest.get("absent_paths") or []:
            base = self._base_tracked(commit, entry["path"])
            if not base:
                self.fail(
                    "back-test",
                    f"absent_path {entry['path']} tracked no files at {commit} either — "
                    f"the assertion cannot fail",
                )

    def _base_text(self, commit: str, rel_root: str) -> str:
        """Joined text of *rel_root* at *commit*.

        Extracted with ``git archive`` into a temp tree and read back through
        the same reader the branch side uses, so both sides go through one
        regex engine. Shelling out to ``git grep`` instead would compare the
        manifest's Python regexes against git's matcher.
        """
        cache_key = f"\x00base\x00{commit}\x00{rel_root}"
        if cache_key in self._joined:
            return self._joined[cache_key]
        # A root that did not exist at *commit* contributes no base text: a
        # multi-root site may name a tree newer than the back-test baseline,
        # and its falsifiability is proved by the root(s) that DID exist.
        if self.git("cat-file", "-e", f"{commit}:{rel_root}").returncode != 0:
            self._joined[cache_key] = ""
            return ""
        with tempfile.TemporaryDirectory() as tmp:
            archive = subprocess.run(
                ["git", "archive", commit, "--", rel_root],
                cwd=self.root,
                capture_output=True,
                check=False,
            )
            if archive.returncode != 0:
                raise RuntimeError(
                    f"git archive {commit} -- {rel_root} failed: "
                    f"{archive.stderr.decode(errors='ignore').strip()}"
                )
            subprocess.run(
                ["tar", "-x", "-C", tmp], input=archive.stdout, check=True, capture_output=True
            )
            sub = ConfigKeyGuard(Path(tmp), self.manifest)
            text = sub.joined(rel_root)
        self._joined[cache_key] = text
        return text

    def _base_tracked(self, commit: str, rel_path: str) -> list[str]:
        proc = self.git("ls-tree", "-r", "--name-only", commit, "--", rel_path)
        return [line for line in proc.stdout.splitlines() if line.strip()]

    # ── driver ──────────────────────────────────────────────────────────

    def run(self, back_test: str | None = None) -> Result:
        self.check_unmapped_keys()
        self.check_phantom_keys()
        self.check_evidence()
        self.check_covered_by_chains()
        self.check_defaults()
        self.check_path_decisions()
        self.check_evidence_vacuity()
        self.check_deleted()
        self.check_orphan_sites()
        self.check_parity()
        self.check_panel_port_markers()
        self.check_branch_self_test()
        self.check_manifest_layout()
        self.check_preset_counts()
        self.check_provider_shape()
        self.check_governed_sets()
        self.check_keeps()
        self.check_absent_paths()
        self.check_union_size()
        if back_test:
            self.back_test(back_test)
        return self.result


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = yaml.safe_load(path.read_text())
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest is not a mapping: {path}")
    missing = [section for section in REQUIRED_SECTIONS if section not in manifest]
    if missing:
        raise ValueError(f"manifest is missing required sections: {missing}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--back-test",
        nargs="?",
        const="",
        default=None,
        metavar="COMMIT",
        help="also prove every orphan regex fires at the merge-base (needs git history; "
        "defaults to the commit recorded in the manifest)",
    )
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    commit = args.back_test
    if commit == "":
        commit = manifest["scan_rules"]["back_test_baseline"]["commit"]

    guard = ConfigKeyGuard(args.repo_root, manifest)
    result = guard.run(back_test=commit)

    for note in result.notes:
        print(note)
    if result.failures:
        print(f"\n{len(result.failures)} failure(s):")
        for failure in result.failures:
            print(f"  {failure}")
        return 1
    counts = (
        len(manifest["keys"]),
        len(manifest["deleted"]),
        sum(len(sites) for sites in manifest["orphan_sites"].values()),
    )
    print(
        f"config-key guard: OK ({counts[0]} keys, {counts[1]} deleted paths, "
        f"{counts[2]} orphan sites" + (f", back-tested against {commit}" if commit else "") + ")"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
