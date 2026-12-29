"""The guided entry about where a host that pulls images gets them.

What a deployment runs is read from a real build of it; what it ran in 2026.11.1
stands in the tables, as the code of that release names it. The entry lists a
deployment exactly when the two differ, and each answer of the guide ends the list.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml

from osprey.cli.build_profile_deploy import (
    deploy_config_overrides,
    parse_deploy_block,
    web_image_axis_overrides,
)
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.deployment.compose_generator import resolve_image_defaults
from osprey.deployment.container_lifecycle import _resolve_prebuilt_images
from osprey.deployment.web_terminals.roster import resolve_cards
from osprey.upgrade.stamp import (
    DEPLOYMENT_ENTRIES,
    current_deployment_format,
    write_deployment_stamp,
)
from osprey.utils.config_writer import config_update_fields
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.cli._lifecycle_build import invoke_build, rendered_config
from tests.upgrade.entry_steps import git_repository, write_file, write_files

ENTRY = DEPLOYMENT_ENTRIES / "050-images-in-registry-mode"
GUIDE = (ENTRY / "guide.md").read_text(encoding="utf-8")

remaining = load_entry_function(ENTRY / "check.py", "remaining")

#: The three keys a pulling `deploy:` block fills, and the web terminals' own tag.
FILLED = ("prebuilt_images", "images.registry", "images.tag")
WEB = "modules.web_terminals"
WEB_TAG = f"{WEB}.image_tag"

REGISTRY = "registry.example.org/accelerator/demo"
MIRROR = "mirror.example.org/demo"
DEPLOY: dict[str, Any] = {
    "ci": "gitlab",
    "registry": {"url": REGISTRY},
    "host": {"name": "demo-deploy", "user": "osprey", "project_path": "/opt/demo"},
}
TERMINALS: dict[str, Any] = {
    "enabled": True,
    "nginx_port": 20000,
    "web_base_port": 20100,
    "users": ["console"],
    "default_tier": "readwrite",
}

YES, NO, TERMINAL_TAG = (
    yaml.safe_load(block)["config"]
    for block in re.findall(r"^ *```yaml\n(.*?)^ *```", GUIDE, re.DOTALL | re.MULTILINE)
)


class Images(NamedTuple):
    """Where a host gets its images: a service's, whether it builds, and the terminals'."""

    service: str
    builds: bool
    terminals: str


#: What a build states, and what the host ran in 2026.11.1. Its web terminals are pulled.
DEPLOYED: dict[str, tuple[dict[str, Any], Images]] = {
    "nothing": ({}, Images("demo-va:local", True, "latest")),
    "prebuilt": ({"prebuilt_images": True}, Images("demo-va:local", False, "latest")),
    "not-prebuilt": ({"prebuilt_images": False}, Images("demo-va:local", True, "latest")),
    "tag": ({"images.tag": "v1"}, Images("demo-va:v1", True, "latest")),
    "no-tag": ({"images.tag": None}, Images("demo-va:local", True, "latest")),
    "registry": (
        {"images.registry": MIRROR},
        Images(f"{MIRROR}/demo-va:local", True, "latest"),
    ),
    "nested": (
        {"images": {"registry": None, "tag": "latest"}},
        Images("demo-va:latest", True, "latest"),
    ),
    "all-but-the-terminals": (
        {"prebuilt_images": True, "images.registry": REGISTRY, "images.tag": "v1"},
        Images(f"{REGISTRY}/demo-va:v1", False, "latest"),
    ),
    "all": (
        {"prebuilt_images": False, "images.registry": None, "images.tag": None},
        Images("demo-va:local", True, "latest"),
    ),
}
#: The same without a `deploy:` block.
ALONE: dict[str, tuple[dict[str, Any], Images]] = {
    "tag": ({"images.tag": "v1"}, Images("demo-va:v1", True, "latest")),
    "number": ({"images.tag": 2026}, Images("demo-va:2026", True, "latest")),
    "latest": ({"images.tag": "latest"}, Images("demo-va:latest", True, "latest")),
    "blank": ({"images.tag": " "}, Images("demo-va:local", True, "latest")),
    "terminals-too": (
        {"images.tag": "v1", WEB_TAG: "stable"},
        Images("demo-va:v1", True, "stable"),
    ),
    "nothing": ({}, Images("demo-va:local", True, "latest")),
}
ROWS = [
    *(pytest.param(DEPLOY, *row, id=f"deploy-{name}") for name, row in DEPLOYED.items()),
    *(pytest.param(None, *row, id=f"alone-{name}") for name, row in ALONE.items()),
]


@pytest.fixture(autouse=True)
def _no_image_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OSPREY_IMAGE_REGISTRY", "OSPREY_IMAGE_TAG", "OSPREY_PREBUILT_IMAGES"):
        monkeypatch.delenv(name, raising=False)


def _images(config: dict[str, Any]) -> Images:
    """What a host does with the rendered *config*."""
    web, registry = config["modules"]["web_terminals"], config.get("registry") or {}
    [terminals] = {card["image"] for card in resolve_cards(web, registry, strict=True)}
    assert terminals.startswith(f"{REGISTRY}/")
    return Images(
        resolve_image_defaults(config)["va"],
        not _resolve_prebuilt_images(config),
        terminals.rpartition(":")[2],
    )


def _document(deploy: dict[str, Any] | None, config: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "Demo",
        "project_name": "demo",
        "extends": "hello-world",
        "provider": "anthropic",
        "model": "claude-haiku-4-5",
        **({"deploy": deploy} if deploy else {}),
        "config": {
            WEB: dict(TERMINALS),
            **({} if deploy else {"registry.url": REGISTRY}),
            **config,
        },
    }


def _lay(root: Path, document: dict[str, Any], rel: str = "profile.yml") -> None:
    write_file(root, rel, yaml.safe_dump(document, sort_keys=False))


def _built(root: Path) -> Images:
    """What the host does with a real build of *root*, which is stamped as upgraded."""
    write_deployment_stamp(root, current_deployment_format())
    write_file(root, "tiers/readwrite.yml", "name: Demo (readwrite)\n")
    result = invoke_build(root)
    assert result.exit_code == 0, result.output
    return _images(rendered_config(root))


def _merged(root: Path, variant: str | None = None) -> dict[str, Any]:
    """The config the build of *root* under *variant* writes, as far as images go."""
    profile = root / "profile.yml"
    overlays = [root / "profiles" / f"{variant}.yml"] if variant else []
    raw = resolve_profile_document(
        yaml.safe_load(profile.read_text(encoding="utf-8")),
        profile,
        warn=False,
        root_overlays=[yaml.safe_load(path.read_text(encoding="utf-8")) for path in overlays],
    ).raw
    config, deploy = raw.get("config") or {}, parse_deploy_block(raw)
    rendered = root.parent / f"{root.name}-config.yml"
    rendered.write_text("project_name: demo\n", encoding="utf-8")
    config_update_fields(rendered, config)
    config_update_fields(rendered, deploy_config_overrides(deploy, config))
    config_update_fields(rendered, web_image_axis_overrides(deploy, config))
    return yaml.safe_load(rendered.read_text(encoding="utf-8"))


def _owed(lines: list[str]) -> list[str]:
    """The keys the sentences ask for."""
    left_out = " ".join(line.partition(" leaves ")[2] for line in lines)
    asked = [key for key in FILLED if f"`{key}`" in left_out]
    return [*asked, *([WEB_TAG] if any(f"state `{WEB_TAG}`" in line for line in lines) else [])]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "demo"
    path.mkdir()
    return path


def test_the_entry_and_its_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    [entry] = [entry for entry in entries if entry.path == ENTRY]
    assert (entry.format, entry.kind) == (50, "guided")
    assert verify_examples(entry) == []


# --- what a host runs --------------------------------------------------------


@pytest.mark.parametrize(("deploy", "config", "before"), ROWS)
def test_a_build_is_listed_when_its_images_come_from_somewhere_else(
    root: Path, deploy: dict[str, Any] | None, config: dict[str, Any], before: Images
) -> None:
    _lay(root, _document(deploy, config))
    owed = _owed(remaining(root))
    assert bool(owed) == (_built(root) != before)


@pytest.mark.parametrize(("deploy", "config", "before"), ROWS)
def test_no_keeps_what_the_host_did(
    root: Path, deploy: dict[str, Any] | None, config: dict[str, Any], before: Images
) -> None:
    _lay(root, _document(deploy, config))
    answer = {**NO, **TERMINAL_TAG}
    _lay(
        root, _document(deploy, {**config, **{key: answer[key] for key in _owed(remaining(root))}})
    )
    assert remaining(root) == []
    assert _built(root) == before


@pytest.mark.parametrize(
    ("config", "before"), DEPLOYED.values(), ids=[f"deploy-{name}" for name in DEPLOYED]
)
def test_yes_pulls_every_image_the_profile_leaves_open(
    root: Path, config: dict[str, Any], before: Images
) -> None:
    _lay(root, _document(DEPLOY, config))
    answer = {**YES, **TERMINAL_TAG}
    _lay(
        root, _document(DEPLOY, {**config, **{key: answer[key] for key in _owed(remaining(root))}})
    )
    assert remaining(root) == []
    now = _built(root)
    assert now.terminals == before.terminals == "latest"
    if not config:
        assert now == Images(f"{REGISTRY}/demo-va:latest", False, "latest")
    if "prebuilt_images" not in config:
        assert not now.builds


def test_yes_with_another_tag_needs_the_tag_of_the_terminals(root: Path) -> None:
    config = {**YES, "images.tag": "v1"}
    _lay(root, _document(DEPLOY, config))
    assert _owed(remaining(root)) == [WEB_TAG]
    _lay(root, _document(DEPLOY, {**config, WEB_TAG: "v1"}))
    assert remaining(root) == []


# --- which builds ------------------------------------------------------------


@pytest.mark.parametrize(
    ("document", "owed"),
    [
        ({"deploy": {**DEPLOY, "image_source": "local"}}, []),
        ({"deploy": {**DEPLOY, "image_source": None}}, [*FILLED]),
        ({"deploy": None}, []),
        ({"deploy": DEPLOY, "config": None}, [*FILLED]),
        ({"deploy": DEPLOY, "config": {"images": None}}, [*FILLED]),
        ({"deploy": DEPLOY, "config": {"images": {"tag": None}}}, [*FILLED[:2]]),
        ({"config": {"images.tag": "v1"}}, []),
        ({"config": {"images.tag": "v1", WEB: {"image_source": "local"}}}, []),
        ({"config": {"images.tag": "v1", f"{WEB}.enabled": False}}, []),
        ({"config": {"images.tag": "v1", WEB: {"enabled": True}}}, [WEB_TAG]),
        ({"config": {"images.tag": "v1", f"{WEB}.enabled": True}}, [WEB_TAG]),
        ({"config": {"images.tag": "v1", "modules": {"web_terminals": {}}}}, [WEB_TAG]),
        ({"config": {"images.tag": True, WEB: {"enabled": True}}}, []),
        ({"config": {"images.tag": "v1", WEB: {"image_tag": None}}}, []),
        ({"config": {"images": {"tag": "v1"}, "images.tag": None, WEB: {}}}, []),
    ],
)
@pytest.mark.parametrize("base", [None, "hello-world"])
def test_what_a_profile_states_decides(
    root: Path, document: dict[str, Any], owed: list[str], base: str | None
) -> None:
    _lay(root, {"name": "x", **({"extends": base} if base else {}), **document})
    assert _owed(remaining(root)) == owed


def test_web_terminals_of_the_demo_preset_are_built_until_the_profile_pulls_them(
    root: Path,
) -> None:
    _lay(root, {"extends": "demo", "config": {"images.tag": "v1"}})
    assert remaining(root) == []
    assert WEB_TAG.rpartition(".")[2] not in _merged(root)["modules"]["web_terminals"]
    pulled = {"images.tag": "v1", f"{WEB}.image_source": "registry"}
    _lay(root, {"extends": "demo", "config": pulled})
    assert _owed(remaining(root)) == [WEB_TAG]
    assert _merged(root)["modules"]["web_terminals"]["image_tag"] == "v1"


@pytest.mark.parametrize("preset", ["demo", "hello-world"])
def test_the_entry_knows_what_each_preset_states(root: Path, preset: str) -> None:
    _lay(root, {"extends": preset})
    config = _merged(root)
    web = (config.get("modules") or {}).get("web_terminals") or {}
    stated = {"enabled": True, "image_source": "local"} if preset == "demo" else {}
    assert {key: web[key] for key in ("enabled", "image_source", "image_tag") if key in web} == (
        stated
    )
    assert "prebuilt_images" not in config
    assert not {"registry", "tag"} & {*(config.get("images") or {})}


def test_each_build_is_judged_with_its_overlay(root: Path) -> None:
    files = {
        "laptop": {"deploy": {"image_source": "local"}},
        "second-host": {"deploy": {"host": {"name": "demo-second"}}},
        "answered": {"config": NO},
        "tagged": {"config": {"images.tag": "v1", WEB: {"enabled": True}}},
    }
    _lay(root, {"deploy": DEPLOY})
    for name, document in files.items():
        _lay(root, document, f"profiles/{name}.yml")
    first, second = remaining(root)
    assert first.endswith(
        "out in the build of `profile.yml` alone, `profiles/second-host.yml` and "
        "`profiles/tagged.yml`: state each under `config:`."
    )
    assert second.startswith("`profiles/tagged.yml` line 2 states `images.tag`, and the web")
    _lay(root, {"deploy": DEPLOY, "config": NO})
    [line] = remaining(root)
    assert line == second


def test_an_overlay_that_starts_to_pull_is_the_place(root: Path) -> None:
    _lay(root, {"deploy": {**DEPLOY, "image_source": "local"}})
    _lay(root, {"name": "x", "deploy": {"image_source": "registry"}}, "profiles/pulls.yml")
    [line] = remaining(root)
    assert line.startswith("`profiles/pulls.yml` line 2 states a `deploy:` block that pulls")


def test_a_dotted_key_wins_over_a_nested_one_of_another_file(root: Path) -> None:
    """Why the guide asks for the spelling the files already use."""
    _lay(root, {"deploy": DEPLOY, "config": NO})
    _lay(root, {"config": {"images": {"tag": "v1"}}}, "profiles/night.yml")
    config = yaml.safe_load((root / "profile.yml").read_text())["config"]
    assert web_image_axis_overrides(None, {**config, "images": {"tag": "v1"}, WEB: {}}) == {}
    nested = {"prebuilt_images": False, "images": {"registry": None, "tag": None}}
    _lay(root, {"deploy": DEPLOY, "config": nested})
    assert remaining(root) == []
    assert resolve_image_defaults(_merged(root, "night"))["va"] == "demo-va:v1"
    assert resolve_image_defaults(_merged(root))["va"] == "demo-va:local"


# --- files the entry cannot judge ---------------------------------------------


@pytest.mark.parametrize("base", ["gone.yml", "profile.yml", "[a, b]", "../site/gone.yml"])
def test_a_base_that_is_not_here_is_named_until_the_build_states_every_answer(
    root: Path, base: str
) -> None:
    write_file(root, "profile.yml", f"name: x\nextends: {base}\n")
    [line] = remaining(root)
    assert line.startswith("`profile.yml` line 2 extends a base that is not here, and it may say")
    write_file(root, "profile.yml", f"extends: {base}\ndeploy: {{image_source: local}}\n")
    assert remaining(root) == []
    write_file(root, "profile.yml", f"extends: {base}\ndeploy: {{ci: gitlab}}\n")
    assert _owed(remaining(root)) == [*FILLED]
    _lay(root, {"extends": base, "deploy": DEPLOY, "config": {**NO}})
    assert remaining(root) == []


@pytest.mark.parametrize("nested", [True, False], ids=["nested-repository", "outside"])
def test_a_base_of_another_repository_is_named_and_can_be_answered_here(
    root: Path, nested: bool
) -> None:
    site = root / "site" if nested else root.parent / "site"
    git_repository(site)
    _lay(site, {"deploy": DEPLOY}, "base.yml")
    base = "site/base.yml" if nested else "../site/base.yml"
    _lay(root, {"extends": base})
    [line] = remaining(root)
    assert line.startswith(f"`{base}` line 1 states a `deploy:` block")
    _lay(root, {"extends": base, "config": NO})
    assert remaining(root) == []


@pytest.mark.parametrize(
    "fault",
    [b"x: [\n", "x: Zürich\n".encode("latin-1"), b"x: 2026-13-45\n", b"x: &x {again: *x}\n"],
    ids=["no-yaml", "no-utf8", "no-date", "holds-itself"],
)
@pytest.mark.parametrize("holds", [True, False])
def test_an_unreadable_overlay_is_named_only_when_its_text_holds_a_key(
    root: Path, fault: bytes, holds: bool
) -> None:
    _lay(root, {"deploy": DEPLOY})
    said = "config:\n  images.tag: v1\n" if holds else "# deploy: {}\nname: x\n"
    path = write_file(root, "profiles/night.yml", said)
    path.write_bytes(path.read_bytes() + fault)
    lines = remaining(root)
    if holds:
        named = "names `images`, and the file cannot be read: repair the file first."
        assert lines[1] == f"`profiles/night.yml` line 2 {named}"
    else:
        [line] = lines
        assert "in the build of" not in line


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("deploy: [{ci: gitlab}]\n", "line 1 sets `deploy` to a list: write it as a block."),
        ("config: {images: [{tag: v1}]}\n", "line 1 sets `images` to a list: write it as a block."),
        (
            f"config:\n  {WEB}: [{{enabled: true}}]\n",
            f"line 2 sets `{WEB}` to a list: write it as a block.",
        ),
        (
            "config:\n  images.tag: [v1]\n",
            "line 2 sets `images.tag` to a block or a list: write it as text, or `null`.",
        ),
        (
            "config: {images: {tag: {a: v1}}}\n",
            "line 1 sets `images.tag` to a block or a list: write it as text, or `null`.",
        ),
        (
            "deploy: {image_source: [local]}\n",
            "line 1 sets `deploy.image_source` to a block or a list: write `registry` or `local`.",
        ),
        (
            f"config:\n  {WEB}:\n    image_source: {{a: local}}\n",
            f"line 3 sets `{WEB}.image_source` to a block or a list: write `registry` or `local`.",
        ),
        (
            "config:\n- images.tag: v1\n",
            "line 2 names `images`, and the file holds a list where a block belongs: repair the "
            "file first.",
        ),
    ],
)
def test_a_value_of_the_wrong_shape_is_named(root: Path, text: str, said: str) -> None:
    write_file(root, "profile.yml", text)
    assert remaining(root) == [f"`profile.yml` {said}"]


def test_logins_and_files_no_build_reads_are_not_read(root: Path) -> None:
    pulls = yaml.safe_dump({"deploy": DEPLOY})
    write_files(root, {"profile.yml": "name: x\n", "tiers/ops.yml": pulls, "old/x.yml": pulls})
    assert remaining(root) == []


def test_a_repository_without_a_profile_has_no_work(root: Path) -> None:
    _lay(root, {"deploy": DEPLOY}, "profiles/night.yml")
    assert remaining(root) == []
