"""The registry's flow words: the typed ``change_copy`` block and ``admin_shows`` flag.

The registry is the one runtime parser of the manifest, so the settings-changes
words and the admin's first-screen flag are typed records on it like the page
sections are, and the settings page reads them from the registry instead of
re-reading the manifest file.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
import yaml
from tests.settings_registry.test_loader import BASE, _load, _write

from osprey.interfaces.web_terminal.settings_page import payload
from osprey.settings_changes.model import DraftedBy, Line
from osprey.settings_changes.store import ADMINS_ENV, STORE_ROOT_ENV, RequestStore
from osprey.settings_registry import (
    AdminShows,
    SettingsRegistryError,
    load_registry,
    packaged_manifest_path,
    registry,
)


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {name: _thaw(child) for name, child in value.items()}
    if isinstance(value, tuple):
        return [_thaw(child) for child in value]
    return value


def _manifest() -> dict[str, Any]:
    return yaml.safe_load(packaged_manifest_path().read_text(encoding="utf-8"))


# ── the packaged manifest ───────────────────────────────────────────────────


def test_the_registry_carries_every_change_copy_word_but_the_provisional_flag() -> None:
    written = dict(_manifest()["change_copy"])
    provisional = written.pop("provisional")
    reg = registry()
    assert _thaw(reg.change_copy) == written
    assert reg.change_copy_provisional is provisional


def test_the_change_copy_is_read_only() -> None:
    words = registry().change_copy
    assert isinstance(words, MappingProxyType)
    assert isinstance(words["faults"], MappingProxyType)
    with pytest.raises(TypeError):
        words["no_tray"] = "changed"  # type: ignore[index]


def test_the_admin_shows_flag_is_typed() -> None:
    reg = registry()
    assert reg.admin_shows is AdminShows.INCOMING
    assert reg.admin_shows == _manifest()["admin_shows"]


# ── load and refusals ───────────────────────────────────────────────────────


def test_absent_blocks_load_as_empty_words_and_incoming(tmp_path: Path) -> None:
    reg = _load(tmp_path)
    assert dict(reg.change_copy) == {}
    assert reg.change_copy_provisional is False
    assert reg.admin_shows is AdminShows.INCOMING


def test_admin_shows_both_loads(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    document["admin_shows"] = "both"
    assert _load(tmp_path, document).admin_shows is AdminShows.BOTH


def test_change_copy_words_load_frozen(tmp_path: Path) -> None:
    document = copy.deepcopy(BASE)
    document["change_copy"] = {
        "provisional": True,
        "no_tray": "No tray.",
        "states": {"sent": "Sent", "live": "Live"},
        "list": ["one", "two"],
    }
    reg = _load(tmp_path, document)
    assert reg.change_copy_provisional is True
    assert "provisional" not in reg.change_copy
    assert reg.change_copy["states"]["live"] == "Live"
    assert reg.change_copy["list"] == ("one", "two")


@pytest.mark.parametrize(
    ("name", "value", "needle"),
    [
        ("admin_shows", "everyone", "admin_shows"),
        ("admin_shows", True, "admin_shows"),
        ("change_copy", ["not", "a", "map"], "change_copy"),
        ("change_copy", {"no_tray": ""}, "change_copy.no_tray"),
        ("change_copy", {"states": {"sent": 3}}, "change_copy.states.sent"),
        ("change_copy", {"provisional": "yes", "no_tray": "No tray."}, "provisional"),
    ],
)
def test_malformed_flow_words_are_refused(tmp_path: Path, name, value, needle) -> None:
    document = copy.deepcopy(BASE)
    document[name] = value
    with pytest.raises(SettingsRegistryError) as caught:
        load_registry(_write(tmp_path, document))
    assert needle in str(caught.value)


# ── the settings page reads them through the registry ───────────────────────


def test_the_page_no_longer_reads_the_manifest_itself() -> None:
    assert not hasattr(payload, "_manifest_flow")


def test_change_words_are_the_registrys_change_copy() -> None:
    assert payload.change_words() == _thaw(registry().change_copy)


def test_the_admin_shows_flag_reaches_the_request_rows(tmp_path: Path) -> None:
    root = tmp_path / "store"
    root.mkdir()
    environ = {STORE_ROOT_ENV: str(root), ADMINS_ENV: "admin"}
    incoming = dataclasses.replace(registry(), admin_shows=AdminShows.INCOMING)
    both = dataclasses.replace(registry(), admin_shows=AdminShows.BOTH)
    # With no requests of its own the admin's own row is hidden under either flag.
    assert set(payload._request_rows(both, environ, "admin", True)) == {"incoming"}
    store = RequestStore(str(root), "admin", admin=True)
    line = Line.draft("approval.tools.entry_create", "skip", "always", marks={"tightens"})
    store.put_line("admin", line, by=DraftedBy.PERSON)
    store.send("admin")
    assert set(payload._request_rows(incoming, environ, "admin", True)) == {"incoming"}
    assert set(payload._request_rows(both, environ, "admin", True)) == {"requests", "incoming"}
