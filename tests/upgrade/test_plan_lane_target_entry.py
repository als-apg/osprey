"""The entry that names each Bluesky plan lane the build refuses.

The build has the last word: the check names a lane exactly when the injector refuses
one of the four shapes, over every kind of deployment and every way the files of a
repository join. Each remedy of the guide is followed, and ``osprey build`` runs on
the profile it leaves.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli import build_injectors
from osprey.cli.build_injectors import _inject_bluesky
from osprey.cli.build_persistence import _apply_config_overrides
from osprey.cli.build_profile_load import _parse_profile
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.build_profile_presets import list_presets
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_connectors.errors import BuildProfileError
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests._builds import init_project, run_build
from tests.upgrade.entry_steps import write_file, write_files

ENTRY = DEPLOYMENT_ENTRIES / "044-plan-lane-target"
GUIDE = (ENTRY / "guide.md").read_text(encoding="utf-8")
CASES = sorted(path.name for path in (ENTRY / "example").iterdir())

remaining = load_entry_function(ENTRY / "check.py", "remaining")

#: Each shape: a text of the build's refusal, and one of the check's sentence.
SHAPES = {
    "no-target": ("cannot know which machine", "no `services.bluesky.target` says"),
    "no-address": ("has no Channel Access address", "without a Channel Access address"),
    "two-addresses": ("this build addresses the lane itself", "an address of its own"),
    "wrong-target": ("this build wires the lane to", "the build wires that lane"),
}
ALONE = "profile.yml alone"
EPICS = "control_system.type: epics"
ENV = "services.bluesky.env: [EPICS_CA_NAME_SERVERS]"


def _refusal(document: dict[str, Any], project: Path) -> str | None:
    """What the build of the resolved *document* says against its plan lane.

    The refusals read ``config.yml`` alone, so the service templates are not copied.
    """
    profile = _parse_profile(document)
    if profile.bluesky is None or not profile.deploy_services:
        return None
    write_file(project, "config.yml", "services: {}\n")
    _apply_config_overrides(project, profile.config)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(build_injectors, "_copy_shared_service_partials", lambda *_: None)
        patch.setattr(build_injectors, "_refresh_service_dir", lambda *_: None)
        try:
            _inject_bluesky(profile.bluesky, project, profile.virtual_accelerator)
        except BuildProfileError as error:
            return str(error)
    return None


def _shape(refusal: str | None) -> str | None:
    """Which of the four shapes *refusal* is about."""
    return next((name for name, (said, _) in SHAPES.items() if said in (refusal or "")), None)


def _refusals(root: Path, project: Path) -> dict[str, str | None]:
    """What the build says of each build of *root*, by its variant."""
    profile = root / "profile.yml"
    said = {}
    for variant in (None, *sorted((root / "profiles").glob("*.yml"))):
        overlays = [yaml.safe_load(variant.read_text(encoding="utf-8"))] if variant else []
        document = resolve_profile_document(
            yaml.safe_load(profile.read_text(encoding="utf-8")),
            profile,
            warn=False,
            root_overlays=overlays,
        ).raw
        name = f"profiles/{variant.name}" if variant else ALONE
        said[name] = _refusal(document, project)
    return said


def _named(root: Path) -> dict[str, set[str]]:
    """The shapes the check names, by build."""
    builds = [ALONE, *(f"profiles/{path.name}" for path in (root / "profiles").glob("*.yml"))]
    named: dict[str, set[str]] = {build: set() for build in builds}
    for said in remaining(root):
        (shape,) = [name for name, (_, text) in SHAPES.items() if text in said]
        file = re.match(r"`(.+?)` line \d+ ", said)[1]
        _, _, listed = said.partition(" This is so in the build of ")
        if listed:
            of = [name for name in builds if f"`{name.removesuffix(' alone')}`" in listed]
        else:
            of = [file] if file in builds else builds
        for build in of:
            named[build].add(shape)
    return named


def _agree(root: Path, project: Path) -> dict[str, str | None]:
    """Hold the check to the build, for each build of *root*; the shape each one has."""
    named = _named(root)
    shapes = {build: _shape(said) for build, said in _refusals(root, project).items()}
    for build, shape in shapes.items():
        assert (shape in named[build]) if shape else not named[build], (build, shape, named)
    return shapes


@pytest.fixture
def agree(tmp_path: Path):
    return lambda files: _agree(write_files(tmp_path / "repo", files), tmp_path / "project")


def test_the_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == ENTRY]
    assert (entry.format, entry.kind) == (44, "guided")
    assert verify_examples(entry) == []


@pytest.mark.parametrize("case", CASES)
def test_an_example_lists_what_the_build_refuses(case: str, tmp_path: Path) -> None:
    shapes = _agree(ENTRY / "example" / case / "before", tmp_path)
    if case == "every-shape":
        assert set(shapes.values()) == set(SHAPES)
    elif case == "overlay-own-base":
        assert shapes == {ALONE: None, "profiles/bench.yml": "no-address"}
    else:
        assert set(shapes.values()) == {None}


# --- the rule ----------------------------------------------------------------

_TYPES = {
    "unset": {},
    "epics": {"control_system.type": "epics"},
    "simulator": {"control_system.type": "virtual_accelerator"},
    "simulator-in-container": {
        "control_system.type": "virtual_accelerator",
        "control_system.connector.virtual_accelerator.serving": "container",
    },
    "simulator-in-process": {
        "control_system.type": "virtual_accelerator",
        "control_system.connector.virtual_accelerator.serving": "in_process",
    },
    "in-process-without-a-type": {
        "control_system.connector.virtual_accelerator.serving": "in_process"
    },
    "standin": {"control_system.type": "standin"},
    "doocs": {"control_system.type": "doocs"},
    "own-connector": {"control_system.type": "lab.control.Connector"},
}
_LANES = {
    "single": {},
    "pair": {"second_lane": True},
    "external": {"external": {"zmq_control_addr": "tcp://q:1", "insecure_plaintext": True}},
}
_SIMULATORS = (None, {}, {"standin": 5066})


#: Every kind of deployment, with each address and each target on each lane.
def _deployments(typed: dict[str, str]) -> Iterator[dict[str, Any]]:
    lanes = ("bluesky", "bluesky_va", "bluesky_live")
    addresses = (None, "EPICS_CA_NAME_SERVERS", "EPICS_CA_ADDR_LIST")
    for lane, simulator, address, target, block in itertools.product(
        _LANES.values(), _SIMULATORS, addresses, (None, "live", "va", "standin"), lanes
    ):
        config: dict[str, Any] = dict(typed)
        if address:
            config[f"services.{block}.env"] = ["HTTPS_PROXY", address]
        if target:
            config[f"services.{block}.target"] = target
        yield {"bluesky": lane, "virtual_accelerator": simulator, "config": config}


@pytest.mark.parametrize("typed", _TYPES.values(), ids=_TYPES)
def test_the_check_names_a_lane_exactly_when_the_build_refuses_its_shape(
    typed: dict[str, str], agree
) -> None:
    for document in _deployments(typed):
        agree({"profile.yml": yaml.safe_dump(document, sort_keys=False)})


@pytest.mark.parametrize(
    "stated",
    [
        "bluesky: {}\nconfig: {services.bluesky.target: prod}\n",
        "bluesky: {}\nconfig: {control_system.type: standin, services.bluesky.target: live}\n",
        "bluesky: {second_lane: true}\nconfig: {control_system.type: doocs}\n",
    ],
    ids=["unknown-target", "no-stand-in", "pair-without-a-machine"],
)
def test_what_no_release_built_is_left_to_the_build(stated: str, tmp_path: Path, agree) -> None:
    assert agree({"profile.yml": stated}) == {ALONE: None}
    assert _refusals(tmp_path / "repo", tmp_path / "project")[ALONE] is not None


_SPELLINGS = {
    "short-type": ("connector: epics\nbluesky: {}\n", "no-address"),
    "short-over-dotted": (
        "connector: epics\nbluesky: {}\nconfig: {control_system.type: doocs}\n",
        "no-address",
    ),
    "nested": (
        "bluesky: {}\nconfig:\n  control_system: {type: epics}\n"
        "  services: {bluesky: {env: [EPICS_CA_ADDR_LIST]}}\n",
        "no-target",
    ),
    "nested-replaces-dotted": (
        f"bluesky: {{}}\nconfig:\n  {EPICS}\n  {ENV}\n  services: {{bluesky: {{target: live}}}}\n",
        "no-address",
    ),
    "dotted-joins-nested": (
        f"bluesky: {{}}\nconfig:\n  {EPICS}\n  services: {{bluesky: {{target: live}}}}\n  {ENV}\n",
        None,
    ),
    "null-target": (
        f"bluesky: {{}}\nconfig:\n  {EPICS}\n  {ENV}\n  services.bluesky.target:\n",
        "no-target",
    ),
    "null-external": (f"bluesky: {{external: }}\nconfig: {{{EPICS}}}\n", "no-address"),
    "null-simulator": (
        f"bluesky: {{}}\nvirtual_accelerator:\nconfig: {{{EPICS}}}\n",
        "no-address",
    ),
    "null-lane": (f"bluesky:\nconfig: {{{EPICS}}}\n", None),
    "no-lane": (f"config: {{{EPICS}, {ENV}}}\n", None),
    "attached": (f"deploy_services: false\nbluesky: {{}}\nconfig: {{{EPICS}}}\n", None),
    "lane-by-its-config-alone": (
        f"virtual_accelerator: {{}}\nconfig: {{{EPICS}, services.bluesky.target: live}}\n",
        None,
    ),
    "simulator-by-its-config-alone": (
        f"bluesky: {{}}\nconfig: {{{EPICS}, services.virtual_accelerator.port: 5064}}\n",
        "no-address",
    ),
}


@pytest.mark.parametrize(("profile", "shape"), _SPELLINGS.values(), ids=_SPELLINGS)
def test_every_spelling_is_read_as_the_build_reads_it(
    profile: str, shape: str | None, agree
) -> None:
    assert agree({"profile.yml": profile}) == {ALONE: shape}


# --- the builds --------------------------------------------------------------


@pytest.mark.parametrize("preset", [*list_presets(), "hello_world", "control-assistant"])
@pytest.mark.parametrize("typed", _TYPES.values(), ids=_TYPES)
@pytest.mark.parametrize("more", [{}, {"virtual_accelerator": None}, {"bluesky": {}}])
def test_a_preset_says_what_the_bundled_one_says(
    preset: str, typed: dict[str, str], more: dict[str, Any], agree
) -> None:
    agree({"profile.yml": yaml.safe_dump({"extends": preset, **more, "config": typed})})


def test_a_lane_a_preset_brings_is_named_where_its_simulator_goes(tmp_path: Path, agree) -> None:
    profile = f"extends: demo\nvirtual_accelerator:\nconfig:\n  {EPICS}\n"
    assert agree({"profile.yml": profile}) == {ALONE: "no-address"}
    (said,) = remaining(tmp_path / "repo")
    assert said.startswith("`profile.yml` line 2 leaves the plan lane")


def test_the_base_of_an_overlay_takes_the_place_of_the_other(tmp_path: Path, agree) -> None:
    files = {
        "profile.yml": "extends: site/ours.yml\n",
        "site/ours.yml": f"extends: deeper.yml\nconfig:\n  {ENV}\n",
        "site/deeper.yml": f"bluesky: {{}}\nconfig:\n  {EPICS}\n  services.bluesky.target: live\n",
        "profiles/bare.yml": "extends: site/deeper.yml\n",
        "profiles/none.yml": "extends:\n",
        "profiles/preset.yml": "extends: demo\n",
        "profiles/same.yml": "name: same\n",
    }
    assert agree(files) == {
        ALONE: None,
        "profiles/bare.yml": "no-address",
        "profiles/none.yml": None,
        "profiles/preset.yml": None,
        "profiles/same.yml": None,
    }
    (said,) = remaining(tmp_path / "repo")
    assert said.startswith("`site/deeper.yml` line 1 ")
    assert said.endswith("This is so in the build of `profiles/bare.yml`.")


def test_an_exclusion_is_applied_at_its_own_layer(agree) -> None:
    drop = "exclude: {config: {services.bluesky.env: [EPICS_CA_NAME_SERVERS]}}\n"
    files = {
        "profile.yml": f"extends: site.yml\nconfig: {{{ENV}}}\n",
        "site.yml": f"{drop}bluesky: {{}}\nconfig: {{{EPICS}, {ENV}}}\n",
        "profiles/drops.yml": drop,
    }
    assert agree(files) == {ALONE: "no-target", "profiles/drops.yml": "no-address"}


def test_an_exclusion_of_a_nested_key_does_nothing(agree) -> None:
    files = {
        "profile.yml": f"bluesky: {{}}\nconfig:\n  {EPICS}\n"
        "  services: {bluesky: {env: [EPICS_CA_NAME_SERVERS]}}\n",
        "profiles/simulator.yml": "virtual_accelerator: {}\n"
        "exclude: {config: {services.bluesky.env: [EPICS_CA_NAME_SERVERS]}}\n",
    }
    assert agree(files) == {ALONE: "no-target", "profiles/simulator.yml": "two-addresses"}


def test_a_place_every_build_has_names_none(tmp_path: Path) -> None:
    files = {
        "profile.yml": f"bluesky: {{}}\nconfig:\n  {EPICS}\n  {ENV}\n",
        "profiles/lab.yml": "name: lab\n",
    }
    (said,) = remaining(write_files(tmp_path, files))
    assert "This is so" not in said
    write_file(tmp_path, "profiles/bench.yml", "extends: gone.yml\n")
    unread, said = remaining(tmp_path)
    assert unread.startswith("`gone.yml` is not here, and what the build of `profiles/bench.yml`")
    assert said.endswith("in the build of `profile.yml` alone and `profiles/lab.yml`.")


@pytest.mark.parametrize(
    ("broken", "why"),
    [
        ("extends: gone.yml\n", "`gone.yml` is not here"),
        ("extends: [site.yml]\n", "`profile.yml` states `extends` in a form no build reads"),
        ("extends: broken.yml\n", "`broken.yml` cannot be read"),
        ("extends: list.yml\n", "`list.yml` holds no profile"),
        ("extends: loop.yml\n", "`loop.yml` extends a file that leads back to itself"),
        ("extends: profile.yml\n", "`profile.yml` extends a file that leads back to itself"),
        ("extends: via-broken.yml\n", "`broken.yml` cannot be read"),
        ("bluesky: [\n", "`profiles/broken.yml` cannot be read"),
        ("- a list\n", "`profiles/broken.yml` holds no profile"),
        ("bluesky: [a]\n", "`profiles/broken.yml` states `bluesky` in a form no build reads"),
        (
            "config: {services: {bluesky: {env: {A: B}}}}\n",
            "`profiles/broken.yml` states `services.bluesky.env` in a form no build reads",
        ),
        (
            "config: {control_system.type: [epics]}\n",
            "`profiles/broken.yml` states `control_system.type` in a form no build reads",
        ),
    ],
)
def test_the_file_that_keeps_a_build_from_being_read_is_named(
    tmp_path: Path, broken: str, why: str
) -> None:
    refused = f"bluesky: {{}}\nconfig:\n  {EPICS}\n"
    files = {
        "profile.yml": refused,
        "broken.yml": "a: [\n",
        "list.yml": "- one\n",
        "loop.yml": "extends: loop.yml\n",
        "via-broken.yml": "extends: broken.yml\n",
        "profiles/broken.yml": broken,
        "profiles/lab.yml": "name: lab\n",
    }
    root = write_files(tmp_path, files)
    unread, said = remaining(root)
    assert unread == (
        f"{why}, and what the build of `profiles/broken.yml` makes of the plan lane depends on "
        "it: repair it first."
    )
    assert said.endswith("in the build of `profile.yml` alone and `profiles/lab.yml`.")
    write_file(root, "profile.yml", refused + "extends: gone.yml\n")
    write_file(root, "profiles/lab.yml", "extends:\n")
    *_unread, said = remaining(root)
    assert said.endswith("in the build of `profiles/lab.yml`.")


def test_a_file_that_is_not_text_is_named(tmp_path: Path) -> None:
    (tmp_path / "profile.yml").write_bytes(b"bluesky: {}\nconnector: epics\nx: \xff\n")
    (said,) = remaining(tmp_path)
    assert said.startswith("`profile.yml` cannot be read, and")


def test_a_broken_file_of_a_repository_without_a_plan_lane_is_not_named(tmp_path: Path) -> None:
    files = {"profile.yml": "name: x\n", "profiles/lab.yml": "# bluesky: {}\nconfig: [\n"}
    assert remaining(write_files(tmp_path, files)) == []


def test_blocks_that_hold_themselves_end(tmp_path: Path) -> None:
    loop = "x: &x\n  again: *x\n"
    files = {"profile.yml": f"{loop}extends: base.yml\nbluesky: {{}}\n", "base.yml": loop}
    (said,) = remaining(write_files(tmp_path, files))
    assert said.startswith("`base.yml` holds a YAML block that holds itself, and")


def test_logins_and_files_no_build_reads_are_not_read(tmp_path: Path) -> None:
    refused = f"bluesky: {{}}\nconfig: {{{EPICS}}}\n"
    files = {"profile.yml": "name: x\n", "tiers/ops.yml": refused, "old/profile.yml": refused}
    assert remaining(write_files(tmp_path, files)) == []


def test_a_repository_without_a_profile_has_no_builds(tmp_path: Path) -> None:
    write_file(tmp_path, "profiles/lab.yml", f"bluesky: {{}}\nconfig: {{{EPICS}}}\n")
    assert remaining(tmp_path) == []


# --- what the guide says -----------------------------------------------------


def _block(heading: str, number: int = 0) -> dict[str, Any]:
    """A YAML block of the guide, by the section it stands in."""
    section = GUIDE.split(f"\n## {heading}\n")[1].split("\n## ")[0]
    blocks = re.findall(r"^( *)```yaml\n(.*?)^\1```", section, re.DOTALL | re.MULTILINE)
    return yaml.safe_load(blocks[number][1])


NO_TARGET = _block("No `services.bluesky.target`")
ADDRESS = _block("No Channel Access address")
SIMULATOR = _block("No Channel Access address", 1)
OVERLAY = _block("A host address on a lane the build addresses itself")
BOTH = _block("A target the build contradicts")
#: The edit for each target that is right where the build wires another machine.
RIGHT = {
    target: _block("A target the build contradicts", number)
    for number, target in enumerate(("live", "va", "standin"), start=1)
}

HOST = {"control_system.type": "epics", "services.bluesky.env": ["EPICS_CA_NAME_SERVERS"]}
WORKER = {"external": {"zmq_control_addr": "tcp://q:1", "insecure_plaintext": True}}
LIVE = {"services.bluesky.target": "live"}
PAIR = {"second_lane": True}
_VA_CONNECTOR = "control_system.connector.virtual_accelerator"
IN_PROCESS = {
    "archiver.type": "mock_archiver",
    "control_system.type": "virtual_accelerator",
    f"{_VA_CONNECTOR}.serving": "in_process",
    f"{_VA_CONNECTOR}.evolve": True,
    f"{_VA_CONNECTOR}.response_delay_ms": 100,
}


def _with(document: dict[str, Any], more: dict[str, Any]) -> dict[str, Any]:
    joined = {**document, **more}
    joined["config"] = {**document.get("config", {}), **more.get("config", {})}
    return joined


def _profile(typed: str, simulator: dict[str, Any] | None = None, **config: Any) -> dict[str, Any]:
    """A deployment with one plan lane, whose control system is the one of *typed*."""
    stated = {"archiver.type": "no_archiver", **_TYPES[typed], **config}
    return {"bluesky": {}, "virtual_accelerator": simulator, "config": stated}


def _targeted(document: dict[str, Any], target: str, lane: str = "bluesky") -> dict[str, Any]:
    return _with(document, {"config": {f"services.{lane}.target": target}})


def _settled(document: dict[str, Any], edit: dict[str, Any]) -> dict[str, Any]:
    """*document* after one *edit* of the guide and what it says to correct then."""
    after = _with(document, edit)
    config = after["config"]
    if edit is BOTH:
        del config["services.bluesky.target"]
    if edit is RIGHT["live"]:
        dropped = [key for key in config if key.startswith(f"{_VA_CONNECTOR}.")]
    else:
        dropped = [
            f"{_VA_CONNECTOR}.evolve",
            f"{_VA_CONNECTOR}.response_delay_ms",
            "services.bluesky.env",
        ]
        if config.get(f"{_VA_CONNECTOR}.serving") == "in_process":
            config[f"{_VA_CONNECTOR}.serving"] = "container"
        if config["control_system.type"] in ("virtual_accelerator", "standin"):
            config["archiver.type"] = "no_archiver"
    for key in dropped:
        config.pop(key, None)
    return after


_IN_PROCESS = _profile("simulator-in-process", **IN_PROCESS)
_CONTAINER = _profile("simulator-in-container", {})
_BESIDE = _profile("epics", {}, **{"archiver.type": "mock_archiver"})
_STANDIN = _profile("standin", {"standin": True})
_OTHER = _profile("doocs", **{"services.bluesky.env": ["EPICS_CA_NAME_SERVERS"]})
_GATEWAY = _with(_profile("epics"), {"config": HOST})
_WORKER = {**_profile("epics"), "bluesky": WORKER}
_ELSEWHERE = _profile(
    "simulator-in-container",
    **{f"{_VA_CONNECTOR}.gateways.read_only.address": "sim.example.org"},
)

#: By remedy: the refused profile, and the profile after the edit.
_REMEDIES = {
    "target-for-a-host-address": (_GATEWAY, _with(_GATEWAY, NO_TARGET)),
    "target-for-a-worker": (_WORKER, _with(_WORKER, NO_TARGET)),
    "address-from-the-host": (_profile("epics"), _with(_profile("epics"), ADDRESS)),
    "address-beside-a-simulator-elsewhere": (_ELSEWHERE, _with(_ELSEWHERE, ADDRESS)),
    "a-simulator": (_profile("epics"), _with(_profile("epics"), SIMULATOR)),
    "name-deleted": (_with(_BESIDE, {"config": HOST}), _BESIDE),
    "name-of-the-second-lane-deleted": (
        _with(
            {**_BESIDE, "bluesky": PAIR},
            {"config": {"services.bluesky_va.env": ["EPICS_CA_NAME_SERVERS"]}},
        ),
        {**_BESIDE, "bluesky": PAIR},
    ),
    "target-deleted": (_targeted(_CONTAINER, "live"), _CONTAINER),
    **{
        f"target-of-{lane}-deleted-in-a-pair-on-{name}": (
            _targeted({**profile, "bluesky": PAIR}, target, lane),
            {**profile, "bluesky": PAIR},
        )
        for name, profile, lane, target in (
            ("epics", _BESIDE, "bluesky", "va"),
            ("epics", _BESIDE, "bluesky_va", "live"),
            ("simulator", _CONTAINER, "bluesky_live", "va"),
            ("standin", _STANDIN, "bluesky_va", "standin"),
        )
    },
    **{
        f"both-machines-on-{name}": (
            _targeted(profile, "live"),
            _settled(_targeted(profile, "live"), BOTH),
        )
        for name, profile in (
            ("epics", _BESIDE),
            ("simulator-in-container", _CONTAINER),
            ("simulator-in-process", _IN_PROCESS),
            ("hello-world", {**_IN_PROCESS, "extends": "hello-world"}),
        )
    },
    **{
        f"{target}-is-right-on-{name}": (
            _targeted(profile, target),
            _settled(_targeted(profile, target), RIGHT[target]),
        )
        for name, profile, targets in (
            ("simulator-in-container", _CONTAINER, ("live", "standin")),
            ("simulator-in-process", _IN_PROCESS, ("live", "standin")),
            ("epics-beside-a-simulator", _BESIDE, ("live", "standin")),
            ("standin", _STANDIN, ("live", "va")),
            ("another-control-system", _OTHER, ("va", "standin")),
        )
        for target in targets
    },
}


_BUILT_LANES = {"bluesky", "bluesky_va", "bluesky_live"}


@pytest.fixture(scope="module")
def deployment(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """A deployment that builds, and its profile without the keys the remedies are about."""
    root = init_project(tmp_path_factory.mktemp("lane"), "hello-world", "lane")
    profile = yaml.safe_load((root / "profile.yml").read_text(encoding="utf-8"))
    del profile["config"][f"{_VA_CONNECTOR}.serving"]
    return root, profile


@pytest.mark.parametrize(("before", "after"), _REMEDIES.values(), ids=_REMEDIES)
def test_each_remedy_of_the_guide_builds(
    before: dict[str, Any], after: dict[str, Any], deployment: tuple[Path, dict[str, Any]]
) -> None:
    root, profile = deployment

    def lay(document: dict[str, Any]) -> list[str]:
        write_file(root, "profile.yml", yaml.safe_dump(_with(profile, document), sort_keys=False))
        return remaining(root)

    assert lay(before) != []
    refused = run_build(root)
    assert refused.exit_code != 0
    assert _shape(" ".join(refused.output.split())), refused.output
    assert lay(after) == []
    built = run_build(root)
    assert built.exit_code == 0, built.output
    config = yaml.safe_load((root / "build" / "config.yml").read_text(encoding="utf-8"))
    lanes = {config["services"][lane]["target"] for lane in _BUILT_LANES & {*config["services"]}}
    stated = after["config"].get("services.bluesky.target")
    assert lanes == {stated} if stated else len(lanes) == (2 if after["bluesky"] == PAIR else 1)


@pytest.mark.parametrize(
    ("overlay", "remedy"),
    [
        ({"virtual_accelerator": {}}, OVERLAY),
        ({"extends": "bare.yml"}, ADDRESS),
        ({"extends": "bare.yml"}, SIMULATOR),
        ({"config": {"control_system.type": "doocs"}, "bluesky": WORKER}, NO_TARGET),
    ],
    ids=["adds-a-simulator", "own-base-host", "own-base-simulator", "worker"],
)
def test_a_remedy_in_the_overlay_leaves_the_profile_as_it_was(
    overlay: dict[str, Any], remedy: dict[str, Any], agree
) -> None:
    files = {
        "profile.yml": "extends: site.yml\nbluesky: {}\n",
        "site.yml": yaml.safe_dump({"config": {**HOST, **LIVE}}),
        "bare.yml": f"config: {{{EPICS}}}\n",
        "profiles/lab.yml": yaml.safe_dump(_with(overlay, remedy)),
    }
    assert agree(files) == {ALONE: None, "profiles/lab.yml": None}


def test_every_shape_has_its_sentence_in_the_guide() -> None:
    assert re.findall(r"^## (.+)$", GUIDE, re.MULTILINE)[2:6] == [
        "No `services.bluesky.target`",
        "No Channel Access address",
        "A host address on a lane the build addresses itself",
        "A target the build contradicts",
    ]
