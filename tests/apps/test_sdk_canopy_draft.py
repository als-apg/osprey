"""``osprey.apps.sdk.read_canopy_draft``: one draft of the calling login, and nothing else.

Each test lays a draft store under ``tmp_path`` the way the CANOPY authoring
tools leave it, ``canopy/drafts/screens`` below the terminal's agent data, and reads it
through a rendered ``config.yml`` that shows CANOPY.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.apps.sdk import CanopyDraft, CanopyDraftUnavailable, _canopy, read_canopy_draft
from osprey_connectors.workspace import reset_config_cache

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256))


def _screen(*images: str) -> bytes:
    widgets = [{"type": "image", "props": {"src": image}} for image in images]
    return json.dumps({"title": "Vacuum", "widgets": widgets}, indent=2).encode()


@pytest.fixture
def render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Write the login's rendered config; by default it shows CANOPY."""
    monkeypatch.chdir(tmp_path)

    def write(panels: Any = None) -> None:
        config = {
            "project_root": str(tmp_path),
            "agent_data": {"base_dir": "var/agent_data"},
            "web": {"panels": {"canopy": {"enabled": True}} if panels is None else panels},
        }
        (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))
        reset_config_cache()

    write()
    yield write
    reset_config_cache()


@pytest.fixture
def store(tmp_path: Path, render) -> Path:  # noqa: ARG001 - the render points at the store
    """Where the login's draft store keeps its screens and their images."""
    drafts = tmp_path / "var" / "agent_data" / "canopy" / "drafts" / "screens"
    drafts.mkdir(parents=True)
    return drafts


def _put(store: Path, relative: str, data: bytes) -> Path:
    path = store / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _reason(draft_id: Any) -> str:
    with pytest.raises(CanopyDraftUnavailable) as info:
        read_canopy_draft(draft_id)
    assert info.value.message
    return info.value.reason


# --- what is read -------------------------------------------------------------


def test_a_draft_is_its_screen_and_the_images_it_names_byte_for_byte(store: Path) -> None:
    screen = _screen("../images/Gauge on.png", "pump.png", "https://example.org/logo.png")
    _put(store, "vacuum/overview.screen.json", screen)
    _put(store, "images/Gauge on.png", PNG)
    _put(store, "vacuum/pump.png", PNG[::-1])
    _put(store, "vacuum/unnamed.png", PNG)

    draft = read_canopy_draft("vacuum/overview")

    assert isinstance(draft, CanopyDraft)
    assert draft.draft_id == "vacuum/overview"
    assert draft.path == "vacuum/overview.screen.json"
    assert draft.screen == screen
    assert dict(draft.images) == {"images/Gauge on.png": PNG, "vacuum/pump.png": PNG[::-1]}
    assert draft.missing == ()


def test_an_image_the_store_does_not_hold_is_named_as_missing(store: Path) -> None:
    _put(store, "overview.screen.json", _screen("gone.png"))

    draft = read_canopy_draft("overview")

    assert dict(draft.images) == {}
    assert draft.missing == ("gone.png",)


def test_an_image_named_twice_is_read_once(store: Path) -> None:
    _put(store, "overview.screen.json", _screen("a.png", "./a.png"))
    _put(store, "a.png", PNG)
    assert list(read_canopy_draft("overview").images) == ["a.png"]


# --- what is refused ------------------------------------------------------------


def test_a_login_that_does_not_show_canopy_has_no_drafts(store: Path, render) -> None:
    _put(store, "overview.screen.json", _screen())
    for panels in ({}, {"canopy": {"enabled": False}}, {"canopy": "yes"}):
        render(panels)
        assert _reason("overview") == "canopy_not_shown"


@pytest.mark.parametrize(
    "draft_id",
    ["", "../overview", "/etc/passwd", "a//b", "a/../b", "a b", "a.screen.json", "a\\b", 7, None],
)
def test_only_a_draft_id_names_a_draft(store: Path, draft_id: Any) -> None:
    _put(store, "overview.screen.json", _screen())
    assert _reason(draft_id) == "bad_draft_id"


@pytest.mark.usefixtures("store")
def test_a_draft_the_store_does_not_hold_is_not_found() -> None:
    assert _reason("overview") == "draft_not_found"
    assert _reason("no/such/folder") == "draft_not_found"


def test_a_login_with_no_store_yet_has_no_draft(store: Path) -> None:
    store.rmdir()
    assert _reason("overview") == "draft_not_found"


@pytest.mark.parametrize("body", [b"not json", b"[1, 2]", b'"text"'])
def test_a_screen_that_is_not_a_json_object_is_unreadable(store: Path, body: bytes) -> None:
    _put(store, "overview.screen.json", body)
    assert _reason("overview") == "draft_unreadable"


@pytest.mark.parametrize(
    "image",
    [
        "../outside.png",
        "../../../etc/secret.png",
        "a/../../outside.png",
        ".hidden/a.png",
        "a\\b.png",
    ],
)
def test_an_image_path_that_leaves_the_store_or_the_grammar_is_refused(
    store: Path, image: str
) -> None:
    _put(store, "overview.screen.json", _screen(image))
    _put(store.parent, "outside.png", PNG)
    assert _reason("overview") == "image_refused"


def test_an_svg_is_not_carried(store: Path) -> None:
    _put(store, "overview.screen.json", _screen("logo.svg"))
    _put(store, "logo.svg", b"<svg/>")
    assert _reason("overview") == "image_refused"


def test_a_linked_screen_is_not_followed(store: Path, tmp_path: Path) -> None:
    outside = _put(tmp_path, "elsewhere.screen.json", _screen())
    (store / "overview.screen.json").symlink_to(outside)
    assert _reason("overview") == "draft_unreadable"


def test_a_linked_image_is_not_followed(store: Path, tmp_path: Path) -> None:
    _put(store, "overview.screen.json", _screen("a.png"))
    (store / "a.png").symlink_to(_put(tmp_path, "secret.png", PNG))
    assert _reason("overview") == "draft_unreadable"


def test_a_linked_folder_is_not_followed(store: Path, tmp_path: Path) -> None:
    _put(tmp_path, "elsewhere/overview.screen.json", _screen())
    (store / "vacuum").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    assert _reason("vacuum/overview") == "draft_unreadable"


def test_a_directory_where_an_image_should_be_is_refused(store: Path) -> None:
    _put(store, "overview.screen.json", _screen("a.png"))
    (store / "a.png").mkdir()
    assert _reason("overview") == "draft_unreadable"


def test_a_named_pipe_is_refused_without_waiting(store: Path) -> None:
    _put(store, "overview.screen.json", _screen("a.png"))
    os.mkfifo(store / "a.png")
    assert _reason("overview") == "draft_unreadable"


# --- the caps -------------------------------------------------------------------


def test_a_file_over_its_cap_is_refused(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_canopy, "MAX_ASSET_BYTES", len(PNG) - 1)
    _put(store, "overview.screen.json", _screen("a.png"))
    _put(store, "a.png", PNG)
    assert _reason("overview") == "draft_too_large"


def test_a_screen_over_its_cap_is_refused(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_canopy, "MAX_ASSET_BYTES", 16)
    _put(store, "overview.screen.json", _screen())
    assert _reason("overview") == "draft_too_large"


def test_a_draft_over_its_total_is_refused(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    screen = _screen("a.png", "b.png")
    monkeypatch.setattr(_canopy, "MAX_TOTAL_BYTES", len(screen) + len(PNG) + 1)
    _put(store, "overview.screen.json", screen)
    _put(store, "a.png", PNG)
    _put(store, "b.png", PNG)
    assert _reason("overview") == "draft_too_large"


def test_a_draft_naming_too_many_images_is_refused(
    store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_canopy, "MAX_FILES", 3)
    _put(store, "overview.screen.json", _screen("a.png", "b.png", "c.png"))
    assert _reason("overview") == "draft_too_large"


# --- the restated grammar -------------------------------------------------------


def test_the_restated_names_are_the_integrations() -> None:
    from osprey.integrations import canopy
    from osprey.integrations.canopy import library
    from osprey.integrations.canopy.push import grammar

    assert _canopy.PANEL_ID == canopy.PANEL_ID
    assert _canopy.PERSONAL_SUBPATH == canopy.PERSONAL_SUBPATH
    assert _canopy.SCREENS_DIRNAME == library.SCREENS_DIRNAME
    assert _canopy.SCREEN_SUFFIX == library.SCREEN_SUFFIX
    assert _canopy.IMAGE_SUFFIXES == library.IMAGE_SUFFIXES
    for name in (
        "ID_PATTERN",
        "ASSET_SEGMENT",
        "PUSH_IMAGE_SUFFIXES",
        "MAX_ASSET_BYTES",
        "MAX_FILES",
        "MAX_TOTAL_BYTES",
    ):
        assert getattr(_canopy, name) == getattr(grammar, name), name
