"""``osprey profile renders`` lists every render a build makes, before any build.

The list is computed from the repo — no ``build/`` is read — and names each
render's images with :func:`~osprey.deployment.web_terminals.roster.resolve_cards`,
the function the build names them with, so a facility CI that builds and pushes
the images it reads can never drift from what compose pulls.

The repo is the exemplar (alice ``readwrite``, bob ``readonly``, carol
``admin``, three shared logins) with one application shown to the admin tier and
to alice alone, so alice's card renders a derived group of the readwrite tier
and the readwrite base group runs no card at all.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from osprey.cli.build_profile import resolve_build_profile
from osprey.cli.build_profile_deploy import deployment_render_groups
from osprey.cli.profile_cmd import profile
from osprey.deployment.web_terminals.roster import resolve_cards
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_facility.format_stamp import current_facility_format, write_facility_stamp
from tests.cli.test_build_render_groups import ALICE_GROUP, APP, LINE, _append, _repo

FIELDS = (
    "name",
    "kind",
    "tier",
    "cards",
    "project",
    "build_context",
    "local_image",
    "registry_image",
)


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The exemplar with the knob application's root line, never built.

    Both rows are stamped current, so no format notice precedes the list.
    """
    root = _repo(tmp_path_factory.mktemp("renders"))
    _append(root / "profile.yml", {"apps": {APP: LINE}})
    write_deployment_stamp(root, current_deployment_format(), release=None)
    write_facility_stamp(root / "facility", current_facility_format())
    return root


def _set_config(repo: Path, key: str, value: str) -> None:
    """Write one dotted key at the top of the profile's ``config:`` block."""
    profile_path = repo / "profile.yml"
    text = profile_path.read_text("utf-8")
    assert "\nconfig:\n" in text
    profile_path.write_text(text.replace("\nconfig:\n", f"\nconfig:\n  {key}: {value}\n", 1))


def _list(repo: Path, *extra: str) -> list[dict[str, Any]]:
    result = CliRunner().invoke(profile, ["renders", "--json", "--repo", str(repo), *extra])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _by_name(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in rows}


def _card_images(repo: Path, source: str) -> dict[str, str]:
    """The image ``resolve_cards`` gives each card's render under *source*."""
    from osprey.cli.build_cmd import profile_model_call_view

    resolved, _ = resolve_build_profile(repo / "profile.yml", None)
    view = profile_model_call_view(resolved, repo, groups=deployment_render_groups(repo))
    web_terminals = dict(view["modules"]["web_terminals"], image_source=source)
    cards = resolve_cards(
        web_terminals, view.get("registry") or {}, project_name=resolved.project_name
    )
    return {card["name"]: card["image"] for card in cards}


def test_it_needs_no_build(repo: Path) -> None:
    assert not (repo / "build").exists()
    _list(repo)
    assert not (repo / "build").exists()


def test_it_lists_the_host_base_derived_and_shared_renders(repo: Path) -> None:
    rows = _list(repo)
    assert rows[0]["name"] == "als-exemplar" and rows[0]["kind"] == "host"
    renders = _by_name(rows)
    assert renders["readonly"]["kind"] == "base"
    assert renders["readonly"]["cards"] == ["bob"]
    assert renders["readwrite"]["kind"] == "base"
    assert renders["readwrite"]["cards"] == []
    assert renders[ALICE_GROUP]["kind"] == "derived"
    assert renders[ALICE_GROUP]["tier"] == "readwrite"
    assert renders[ALICE_GROUP]["cards"] == ["alice"]
    for shared in ("logbook", "knowledge", "channel-finder"):
        assert renders[shared]["kind"] == "shared"
        assert renders[shared]["cards"] == [shared]


def test_every_row_carries_the_stable_fields(repo: Path) -> None:
    for row in _list(repo):
        assert tuple(row) == FIELDS
        assert row["project"] and row["build_context"]


def test_a_group_row_names_its_project_and_build_context(repo: Path) -> None:
    alice = _by_name(_list(repo))[ALICE_GROUP]
    assert alice["project"] == "als-exemplar-readwrite-knob"
    assert alice["build_context"] == "build/als-exemplar-readwrite-knob"


def test_every_image_is_named_and_is_the_one_resolve_cards_names(repo: Path) -> None:
    rows = _list(repo)
    for row in rows:
        assert row["local_image"], row
        assert row["registry_image"], row
    local, registry = _card_images(repo, "local"), _card_images(repo, "registry")
    for row in rows:
        for card in row["cards"]:
            assert row["local_image"] == local[card]
            assert row["registry_image"] == registry[card]


def test_a_render_no_card_runs_is_named_as_a_card_on_it_would_be(repo: Path) -> None:
    readwrite = _by_name(_list(repo))["readwrite"]
    assert readwrite["local_image"] == "als-exemplar-readwrite:local"
    assert readwrite["registry_image"].endswith("/web-terminal-readwrite:latest")


def test_a_person_with_a_file_is_listed_with_their_own_image(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    root = _repo(tmp_path_factory.mktemp("renders-person"))
    _append(root / "profile.yml", {"apps": {APP: LINE}})
    (root / "users").mkdir(exist_ok=True)
    (root / "users" / "alice.yml").write_text("skills: []\n", encoding="utf-8")

    rows = _list(root)
    renders = _by_name(rows)

    alice = renders["alice"]
    assert tuple(alice) == FIELDS
    assert alice["kind"] == "person"
    assert alice["tier"] == "readwrite"
    assert alice["cards"] == ["alice"]
    assert alice["project"] == "als-exemplar-alice"
    assert alice["build_context"] == "build/als-exemplar-alice"
    assert alice["local_image"] == "als-exemplar-alice:local"
    assert alice["registry_image"].endswith("/web-terminal-alice:latest")
    # Her group is still built, under its own name, though her card runs her render.
    group = renders[ALICE_GROUP]
    assert group["local_image"] == "als-exemplar-readwrite-knob:local"
    assert group["registry_image"].endswith("/web-terminal-readwrite-knob:latest")
    assert rows[-1]["name"] == "alice"


def test_the_text_output_is_one_row_per_render(repo: Path) -> None:
    result = CliRunner().invoke(profile, ["renders", "--repo", str(repo)])
    assert result.exit_code == 0, result.output
    names = [row["name"] for row in _list(repo)]
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert lines[0].split()[0] == "NAME"
    assert [line.split()[0] for line in lines[1:]] == names


def test_the_help_says_what_ci_does_and_that_image_tag_variables_must_be_set() -> None:
    result = CliRunner().invoke(profile, ["renders", "--help"])
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert "CI" in text
    assert "image_tag" in text


def test_an_image_tag_variable_expands_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path)
    _append(root / "profile.yml", {"apps": {APP: LINE}})
    _set_config(root, "modules.web_terminals.image_tag", "${TAG}")
    monkeypatch.setenv("TAG", "v1.2.3")
    renders = _by_name(_list(root))
    assert renders[ALICE_GROUP]["registry_image"].endswith("/web-terminal-readwrite-knob:v1.2.3")
    assert renders["readonly"]["registry_image"].endswith(":v1.2.3")
    assert renders["readwrite"]["registry_image"].endswith(":v1.2.3")


def test_an_unset_image_tag_variable_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _repo(tmp_path)
    _set_config(root, "modules.web_terminals.image_tag", "${TAG}")
    monkeypatch.delenv("TAG", raising=False)
    result = CliRunner().invoke(profile, ["renders", "--json", "--repo", str(root)])
    assert result.exit_code != 0
    assert "TAG" in result.output


def test_a_shared_login_written_as_a_mapping_is_listed_as_shared(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A ``shared:`` entry may be ``{name, access}``; its render is still a shared row."""
    root = _repo(tmp_path_factory.mktemp("renders-shared-mapping"))
    _append(root / "profile.yml", {"apps": {APP: LINE}})
    profile_path = root / "profile.yml"
    text = profile_path.read_text("utf-8")
    plain = "      - logbook "
    assert text.count(plain) == 1
    profile_path.write_text(
        text.replace(plain, "      - name: logbook\n        access: [tier:admin]\n       ", 1),
        encoding="utf-8",
    )

    renders = _by_name(_list(root))

    assert renders["logbook"]["kind"] == "shared"
    assert renders["logbook"]["cards"] == ["logbook"]
