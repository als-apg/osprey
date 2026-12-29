"""Acceptance of the person layer, end to end, on the two-person fixture deployment.

Every case copies ``fixtures/person_layer/`` (alice and bob on the ``readonly``
access level, no ``users/``) under ``tmp_path`` and runs the real ``osprey build``
and ``osprey validate``; the checked-in fixture itself never gains a ``users/``.

- A person file adds exactly the declared deltas to ``build/``: the person's render
  and image context, the deployment render that lists every render (its image
  context copy included), and the host stamp ``build/.osprey-manifest.json``.
  Every access-level render and image context, manifest and ``preset_hash``
  included, is byte-identical with and without it.
- Editing the file is reported as drift, and the rebuild moves only the person's
  render and the host stamp.
- The person's render holds its access level's write ceiling, approval switch and
  default, ``setup_patch`` approval and deployment-editing doors.
- One table drives build/validate parity: each row is the accepted base plus one
  edit and the exact refusal it must meet. The build prints that refusal and no
  other; ``osprey validate`` on the deployment and on the one person file print
  the identical sentence and exit 2.
- Moving the person to another access level re-applies the file there; a move to
  a level where the chosen action's server is off is refused.
- In registry mode a person's image is pulled with the tier images, so a person
  image missing from the registry fails the deploy's pull as a tier's does.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.validate_cmd import validate
from osprey.deployment.staleness import DriftState, check_drift
from osprey.deployment.web_terminals.roster import tier_privileges
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from tests._builds import run_build
from tests.cli.test_person_layer_baseline import (
    MANIFEST_NAME,
    copy_fixture,
    pinned_host,
    tree_digests,
)

pytestmark = pytest.mark.slow

PROJECT = "pl"
LEVEL = "readonly"
PERSON = "alice"

#: The accepted person file every comparison and every parity row starts from:
#: one approval choice that differs from the access level's default (``always``),
#: so its effect is visible in the render.
CHOICE = "config:\n  approval.tools.draft_concept: skip\n"

#: The accepted base of the parity table: one approval choice and one skill.
BASE = "config:\n  approval.tools.draft_concept: always\nskills:\n  - setup-mode\n"

ONLY = (
    "a person file sets only per-action approval choices "
    "(approval.tools.<tool>: refuse | always | skip) and skills."
)

#: What a person file adds to ``build/`` beside the person's own render and image.
#: The live switches service's staged config carries the login roster, which
#: gains the person's login.
DEPLOYMENT_RENDER_DELTAS = frozenset(
    {
        "config.yml",
        "settings-sources.json",
        "services/live_switches/config.yml",
        MANIFEST_NAME,
        f".image/{PROJECT}/build/config.yml",
        f".image/{PROJECT}/build/settings-sources.json",
        f".image/{PROJECT}/build/{MANIFEST_NAME}",
    }
)

#: The host stamp, and the deployment image context's copy of it.
HOST_STAMP = frozenset({MANIFEST_NAME, f".image/{PROJECT}/build/{MANIFEST_NAME}"})

_PERSON_PREFIXES = (f"{PROJECT}-{PERSON}/", f".image/{PROJECT}-{PERSON}/")


# --- deployment helpers ------------------------------------------------------


def _deployment(parent: Path, people: dict[str, str] | None = None) -> Path:
    repo = copy_fixture(parent)
    for name, text in (people or {}).items():
        _write_person(repo, name, text)
    return repo


def _write_person(repo: Path, name: str, text: str) -> None:
    users = repo / "users"
    users.mkdir(exist_ok=True)
    (users / f"{name}.yml").write_text(text, encoding="utf-8")


def _write_tier(repo: Path, stem: str, config_text: str = "") -> None:
    (repo / "tiers" / f"{stem}.yml").write_text(
        f"name: {stem.capitalize()}\n{config_text}", encoding="utf-8"
    )


def _edit_profile(repo: Path, edit: Callable[[dict[str, Any]], None]) -> None:
    path = repo / "profile.yml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    edit(document["config"])
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def _set_terminals(repo: Path, **values: Any) -> None:
    """Set (or, with ``None``, remove) ``modules.web_terminals.<key>`` in profile.yml."""

    def edit(config: dict[str, Any]) -> None:
        for key, value in values.items():
            dotted = f"modules.web_terminals.{key}"
            if value is None:
                config.pop(dotted, None)
            else:
                config[dotted] = value

    _edit_profile(repo, edit)


def _set_card(repo: Path, **fields: Any) -> None:
    """Set (or, with ``None``, remove) fields of alice's roster card."""

    def edit(config: dict[str, Any]) -> None:
        users = config["modules.web_terminals.users"]
        card = next(entry for entry in users if entry["name"] == PERSON)
        for key, value in fields.items():
            if value is None:
                card.pop(key, None)
            else:
                card[key] = value

    _edit_profile(repo, edit)


def _build(repo: Path):
    with pinned_host():
        return run_build(repo)


def _built(repo: Path) -> Path:
    result = _build(repo)
    assert result.exit_code == 0, result.output
    return repo


def _build_dir(repo: Path) -> Path:
    return repo / "build"


def _render_config(repo: Path, render: str) -> dict[str, Any]:
    return yaml.safe_load((_build_dir(repo) / render / "config.yml").read_text(encoding="utf-8"))


def _render_manifest(repo: Path, render: str) -> dict[str, Any]:
    return json.loads((_build_dir(repo) / render / MANIFEST_NAME).read_text(encoding="utf-8"))


def _catalog(repo: Path) -> dict[str, Any]:
    config = yaml.safe_load((_build_dir(repo) / "config.yml").read_text(encoding="utf-8"))
    return config["modules"]["web_terminals"]["renders"]


def _changed(before: dict[str, str], after: dict[str, str]) -> set[str]:
    return {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}


def _outside_person(paths: set[str]) -> set[str]:
    return {path for path in paths if not path.startswith(_PERSON_PREFIXES)}


def _dig(document: dict[str, Any], dotted: str) -> Any:
    node: Any = document
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


# --- output parsing ----------------------------------------------------------


def _flat(text: str) -> str:
    return " ".join(text.split())


def _build_refusals(output: str) -> list[str]:
    """Every refusal a failed build printed, flattened.

    The build reports a refusal of the person layer or of an access level as one
    ``✗ Build error:`` block, and a refusal of the deployment profile itself as the
    bulleted ``Profile validation failed:`` list ``osprey validate`` prints.
    """
    flat = _flat(output)
    marker = "✗ Build error: "
    if marker not in flat:
        return _validate_refusals(output)
    assert flat.count(marker) == 1, output
    body = flat.split(marker, 1)[1]
    assert body.endswith("Aborted!"), output
    body = body.removesuffix("Aborted!").strip()
    return [body.removeprefix("Profile validation failed: ")]


def _validate_refusals(output: str) -> list[str]:
    """Every ``  - <refusal>`` bullet under ``Error: Profile validation failed:``, flattened."""
    lines = output.splitlines()
    head = next(i for i, line in enumerate(lines) if line == "Error: Profile validation failed:")
    refusals: list[str] = []
    for line in lines[head + 1 :]:
        if line.startswith("  - "):
            refusals.append(line[4:])
        elif line.strip() and refusals:
            refusals[-1] += " " + line.strip()
    return [_flat(refusal) for refusal in refusals]


def _validate(target: Path):
    with pinned_host():
        return CliRunner().invoke(validate, [str(target)])


# --- the declared deltas -----------------------------------------------------


@pytest.fixture(scope="module")
def bare(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fixture as checked in (no ``users/``), built."""
    return _built(_deployment(tmp_path_factory.mktemp("bare")))


@pytest.fixture(scope="module")
def with_person(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The fixture with alice's accepted person file, built."""
    return _built(_deployment(tmp_path_factory.mktemp("person"), {PERSON: CHOICE}))


def test_a_person_file_adds_only_the_declared_deltas(bare: Path, with_person: Path) -> None:
    without, with_ = tree_digests(bare), tree_digests(with_person)
    changed = _changed(without, with_)

    person_paths = {path for path in with_ if path.startswith(_PERSON_PREFIXES)}
    assert f"{PROJECT}-{PERSON}/config.yml" in person_paths
    assert f".image/{PROJECT}-{PERSON}/build/config.yml" in person_paths
    assert not any(path.startswith(_PERSON_PREFIXES) for path in without)

    assert _outside_person(changed) <= DEPLOYMENT_RENDER_DELTAS


def test_every_access_level_render_and_manifest_is_byte_identical(
    bare: Path, with_person: Path
) -> None:
    without, with_ = tree_digests(bare), tree_digests(with_person)
    for prefix in (f"{PROJECT}-{LEVEL}/", f".image/{PROJECT}-{LEVEL}/"):
        level_files = {path for path in without if path.startswith(prefix)}
        assert level_files, prefix
        assert {path for path in with_ if path.startswith(prefix)} == level_files
        assert {path: with_[path] for path in level_files} == {
            path: without[path] for path in level_files
        }
    # The digest map normalizes the manifests; the preset hash is also compared raw.
    for render in (f"{PROJECT}-{LEVEL}", f".image/{PROJECT}-{LEVEL}/build"):
        assert (
            _render_manifest(with_person, render)["creation"]["preset_hash"]
            == _render_manifest(bare, render)["creation"]["preset_hash"]
        ), render


def test_the_deployment_render_changes_only_by_the_person_catalog_entry(
    bare: Path, with_person: Path
) -> None:
    without = yaml.safe_load((_build_dir(bare) / "config.yml").read_text(encoding="utf-8"))
    with_ = yaml.safe_load((_build_dir(with_person) / "config.yml").read_text(encoding="utf-8"))
    entry = with_["modules"]["web_terminals"]["renders"].pop(PERSON)
    assert entry["kind"] == "person"
    assert entry["tier"] == LEVEL
    for document in (without, with_):
        document.pop("project_root", None)
    assert with_ == without


# --- editing the file ----------------------------------------------------------


def test_editing_the_file_reports_drift_and_moves_only_the_person_and_the_stamp(
    tmp_path: Path,
) -> None:
    repo = _deployment(tmp_path, {PERSON: CHOICE})
    _built(repo)
    # The first build seeds the profile's empty context directories, which the
    # next build lists; settle the tree before taking the reference.
    _built(repo)
    before = tree_digests(repo)
    image_stamp = repo / "build" / f".image/{PROJECT}/build/{MANIFEST_NAME}"
    preset_hash = json.loads(image_stamp.read_text(encoding="utf-8"))["creation"]["preset_hash"]
    assert check_drift(repo).state is DriftState.CLEAN

    _write_person(repo, PERSON, CHOICE.replace("skip", "always"))
    drift = check_drift(repo)
    assert drift.state is DriftState.DRIFT
    assert drift.changed_keys == (f"users/{PERSON}.yml",)

    _built(repo)
    changed = _changed(before, tree_digests(repo))
    assert any(path.startswith(_PERSON_PREFIXES) for path in changed)
    assert _outside_person(changed) == HOST_STAMP
    # The deployment image's stamp moves, but not the preset hash it records.
    stamped = json.loads(image_stamp.read_text(encoding="utf-8"))["creation"]["preset_hash"]
    assert stamped == preset_hash
    assert check_drift(repo).state is DriftState.CLEAN


# --- the write ceiling and the doors -------------------------------------------

_LEVEL_DECIDED = (
    "control_system.writes",
    "approval.enabled",
    "approval.default_policy",
    "approval.tools.setup_patch",
)


def test_the_person_render_keeps_the_access_levels_ceiling_approval_and_doors(
    with_person: Path,
) -> None:
    person = _render_config(with_person, f"{PROJECT}-{PERSON}")
    level = _render_config(with_person, f"{PROJECT}-{LEVEL}")

    assert _dig(person, "approval.tools.draft_concept") == "skip"
    assert _dig(level, "approval.tools.draft_concept") != "skip"
    for dotted in _LEVEL_DECIDED:
        assert _dig(person, dotted) == _dig(level, dotted), dotted
    assert tier_privileges(person) == tier_privileges(level)


# --- build/validate parity -------------------------------------------------------

Edit = Callable[[Path], None]


def _person_edit(text: str, name: str = PERSON) -> Edit:
    return lambda repo: _write_person(repo, name, text)


def _added_choice(line: str) -> Edit:
    """The base with one more line under its ``config:`` block (line 3)."""
    return _person_edit(BASE.replace("always\n", f"always\n  {line}\n", 1))


def _tier_edit(config_text: str) -> Edit:
    return lambda repo: _write_tier(repo, LEVEL, f"config:\n{config_text}")


def _app_render(repo: Path) -> None:
    """A shared app spelled as a mapping, and a person file named like its render."""
    _write_tier(repo, "ops")
    _set_terminals(repo, shared=[{"name": "ops"}])
    _write_person(repo, "ops", BASE)


def _unresolved_role(repo: Path) -> None:
    _set_terminals(repo, authorization={"roles": {"op": {"tier": LEVEL}}})
    _set_card(repo, tier=None, role="ghost")


def _no_edit(_repo: Path) -> None:
    return None


_LEAN_SERVER = "  claude_code.servers.osprey_facility_knowledge.enabled: false\n"

# (id, edit, the person file validated alone, the exact refusal or None)
PARITY_ROWS = [
    pytest.param(_no_edit, PERSON, None, id="accepted-base"),
    # --- C5: scope ---
    pytest.param(
        _added_choice("system.timezone: UTC"),
        PERSON,
        "users/alice.yml:3: `system.timezone` is set once for the whole deployment, in "
        "profile.yml, not for one person. Remove it from person file `users/alice.yml`; " + ONLY,
        id="c5-deployment-scoped",
    ),
    # --- C5: approval choices and actions ---
    pytest.param(
        _added_choice("approval.tools.execute: skip"),
        PERSON,
        # A framework-governed tool is refused at the one parse point.
        "users/alice.yml: `approval.tools.execute` is retired; the write switch's slider "
        "on the control-target chip (off / asked / allowed) decides whether a governed "
        "write asks, so a per-tool policy for it is not read; "
        "delete it.",
        id="c5-write-switch-tool",
    ),
    pytest.param(
        _tier_edit(_LEAN_SERVER),
        PERSON,
        "users/alice.yml:2: `draft_concept` is not an action of access level `readonly`: no "
        "tool server serves it. Remove `approval.tools.draft_concept` from person file "
        "`users/alice.yml`, or correct the tool name.",
        id="c5-server-off",
    ),
    # --- C6: binding ---
    pytest.param(
        _app_render,
        "ops",
        "users/ops.yml: 'ops' is a shared login in modules.web_terminals.shared, a card "
        "everyone on the roster opens; a person file is laid over one person's own card only. "
        "Delete users/ops.yml.",
        id="c6-app-render-is-a-shared-login",
    ),
    pytest.param(
        _person_edit(BASE, "alcie"),
        "alcie",
        "users/alcie.yml: 'alcie' is not on the roster (modules.web_terminals.users); "
        "rename it to `users/alice.yml` or delete it.",
        id="c6-not-on-roster",
    ),
    pytest.param(
        _unresolved_role,
        PERSON,
        "modules.web_terminals.users entry 'alice' has role 'ghost', which is not declared "
        "under modules.web_terminals.authorization.roles (declared: 'op'); the entry would "
        "silently render with the deployment's default tier",
        id="c6-unresolved-role",
    ),
    pytest.param(
        lambda repo: (_set_terminals(repo, default_tier=None), _set_card(repo, tier=None)),
        PERSON,
        "web terminals need a modules.web_terminals.renders catalog and a default_tier "
        "naming one of its entries; each terminal runs its render's project at "
        "/app/<project>",
        id="c6-binds-no-level",
    ),
    pytest.param(
        lambda repo: _set_card(repo, tier="missing"),
        PERSON,
        "modules.web_terminals user 'alice' references tier 'missing', which names no "
        "tier: there is no tiers/missing.yml",
        id="c6-not-a-tier-file",
    ),
    # --- the tier scope class ---
    pytest.param(
        _tier_edit("  system.timezone: UTC\n"),
        PERSON,
        "tiers/readonly.yml:3 sets system.timezone, which the deployment decides for "
        "every login: set it in profile.yml and remove it from tiers/readonly.yml.",
        id="tier-deployment-scoped",
    ),
    pytest.param(
        _tier_edit("  control_system.type: mock\n"),
        PERSON,
        "tiers/readonly.yml:3 sets control_system.type, which the deployment decides "
        "for every login: set it in profile.yml and remove it from tiers/readonly.yml. "
        "To start these logins on another machine, set "
        "control_system.target_switch.start to `live`, `va` or `standin`.",
        id="tier-control-type",
    ),
]


@pytest.mark.parametrize(("edit", "target", "message"), PARITY_ROWS)
def test_build_and_validate_refuse_with_the_same_sentence(
    tmp_path: Path, edit: Edit, target: str, message: str | None
) -> None:
    repo = _deployment(tmp_path, {PERSON: BASE})
    edit(repo)
    write_deployment_stamp(repo, current_deployment_format(), release=None)

    built = _build(repo)
    whole = _validate(repo)
    alone = _validate(repo / "users" / f"{target}.yml")

    if message is None:
        assert built.exit_code == 0, built.output
        assert whole.exit_code == 0, whole.output
        assert "Profile is valid" in whole.output
        assert alone.exit_code == 0, alone.output
        assert "Person file is valid" in alone.output
        return

    assert built.exit_code != 0, built.output
    assert _build_refusals(built.output) == [_flat(message)]
    for result in (whole, alone):
        assert result.exit_code == 2, result.output
        assert _validate_refusals(result.output) == [_flat(message)]


# --- moving the person to another access level ---------------------------------


def test_moving_the_person_re_applies_the_file_on_the_new_level(tmp_path: Path) -> None:
    repo = _deployment(tmp_path, {PERSON: CHOICE})
    _built(repo)

    _write_tier(repo, "operator")
    _set_card(repo, tier="operator")
    _built(repo)

    manifest = _render_manifest(repo, f"{PROJECT}-{PERSON}")
    assert Path(manifest["build_args"]["profile_path"]).as_posix().endswith("tiers/operator.yml")
    assert _catalog(repo)[PERSON]["tier"] == "operator"
    person = _render_config(repo, f"{PROJECT}-{PERSON}")
    level = _render_config(repo, f"{PROJECT}-operator")
    assert _dig(person, "approval.tools.draft_concept") == "skip"
    assert _dig(level, "approval.tools.draft_concept") != "skip"
    for dotted in _LEVEL_DECIDED:
        assert _dig(person, dotted) == _dig(level, dotted), dotted


def test_moving_to_a_level_where_the_actions_server_is_off_is_refused(tmp_path: Path) -> None:
    repo = _deployment(tmp_path, {PERSON: CHOICE})
    _built(repo)

    _write_tier(repo, "lean", f"config:\n{_LEAN_SERVER}")
    _set_card(repo, tier="lean")
    result = _build(repo)

    assert result.exit_code != 0, result.output
    assert _build_refusals(result.output) == [
        _flat(
            "users/alice.yml:2: `draft_concept` is not an action of access level `lean`: no "
            "tool server serves it. Remove `approval.tools.draft_concept` from person file "
            "`users/alice.yml`, or correct the tool name."
        )
    ]


# --- registry mode ---------------------------------------------------------------


def test_a_registry_mode_person_image_is_pulled_with_the_tier_images(tmp_path: Path) -> None:
    from osprey.deployment.web_terminals.artifacts import write_web_terminal_artifacts
    from osprey.deployment.web_terminals.provision import web_stack_compose_cmd

    repo = _deployment(tmp_path, {PERSON: CHOICE})

    def registry_mode(config: dict[str, Any]) -> None:
        config["modules.web_terminals.image_source"] = "registry"
        config["modules.web_terminals.image_tag"] = "1.2"
        config["registry.url"] = "reg.example"
        config["deploy.fqdn"] = "pl.example.org"

    _edit_profile(repo, registry_mode)
    _built(repo)

    config = yaml.safe_load((_build_dir(repo) / "config.yml").read_text(encoding="utf-8"))
    written = write_web_terminal_artifacts(config, repo)
    compose_file = next(path for path in written if path.name == "docker-compose.web.yml")
    services = yaml.safe_load(compose_file.read_text(encoding="utf-8"))["services"]

    person, neighbour = services[f"web-{PERSON}"], services["web-bob"]
    assert person["image"] == f"reg.example/web-terminal-{PERSON}:1.2"
    assert neighbour["image"] == "reg.example/web-terminal:1.2"
    # Neither can be built in place of a missing tag: both come from the registry
    # under the same pull policy, so a tag the registry lacks fails the pull alike.
    for service in (person, neighbour):
        assert "build" not in service
    assert person.get("pull_policy") == neighbour.get("pull_policy")

    # The deploy's registry-mode pull reads this one file and names no service:
    # every web-terminal image, the person's included, is pulled together.
    command = web_stack_compose_cmd(config, [], repo_root=repo)
    files = [command[i + 1] for i, word in enumerate(command) if word == "-f"]
    assert files == [str(compose_file)]
