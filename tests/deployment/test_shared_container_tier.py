"""A shared container's tier is its logins', and each write is still its owner's.

The build stages a container that answers for logins at the highest tier one of
them holds (:func:`~osprey.deployment.compose_generator.with_shared_container_tier`),
whatever the root render's own tier is: that one is the root agent's ceiling.
These rows hand the staged section to the connector's write verdict, under a
bound control-context tree as the container has it, and read who may write.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from osprey.deployment.compose_generator import with_login_tiers, with_shared_container_tier
from osprey.deployment.web_terminals.login_tiers import shared_container_tier
from osprey_connectors import control_context, posture_store
from osprey_connectors_tests._harness import write_payload

TARGET = "live"
WRITER = "alice"
ASKER = "carol"
READER = "bob"
STRANGER = "mallory"
LOGIN_TIERS = {WRITER: "allowed", ASKER: "asked", READER: "never"}


def _staged(root_writes: str, login_tiers: dict[str, str]) -> dict[str, Any]:
    """The ``control_system`` section the build stages over a root at *root_writes*."""
    document = {"control_system": {"type": "epics", "writes": root_writes}}
    staged = with_shared_container_tier(with_login_tiers(document, login_tiers), login_tiers)
    return staged["control_system"]


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A provisioned tree where every login has switched the target to ``allowed``."""
    tree = tmp_path / posture_store.STATE_DIR_NAME
    tree.mkdir()
    (tree / posture_store.CONTROL_TREE_MARKER_NAME).write_text("provisioned\n", encoding="utf-8")
    for owner in (*LOGIN_TIERS, STRANGER):
        payload = control_context.ControlContext(
            target=TARGET, generation=1, switch_epoch=1
        ).to_payload()
        payload["switch"] = {TARGET: "allowed"}
        write_payload(tree / owner / control_context.RECORD_FILENAME, payload)
    for name in (
        posture_store.CONTROL_OWNER_ENV_VAR,
        posture_store.DISPATCH_RUN_ENV_VAR,
        posture_store.LAUNCH_POSTURE_ENV_VAR,
        "OSPREY_EXECUTION_MODE",
        "OSPREY_SESSION_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(posture_store.CONTROL_CONTEXT_TREE_ENV_VAR, str(tree))
    control_context.invalidate_cache()
    yield tree
    control_context.invalidate_cache()


@pytest.mark.parametrize(
    ("login_tiers", "tier"),
    [
        ({"a": "never", "b": "asked", "c": "allowed"}, "allowed"),
        ({"a": "never", "b": "asked"}, "asked"),
        ({"a": "never"}, "never"),
    ],
)
@pytest.mark.parametrize("root", ["never", "asked", "allowed"])
def test_the_tier_is_the_highest_a_login_holds(
    root: str, login_tiers: dict[str, str], tier: str
) -> None:
    assert shared_container_tier({"writes": root}, login_tiers) == tier


@pytest.mark.parametrize("root", ["never", "asked", "allowed"])
@pytest.mark.parametrize("login_tiers", [{}, None, {"a": "on"}, {"a": True}, "allowed"])
def test_a_map_that_names_no_tier_keeps_the_roots(root: str, login_tiers: Any) -> None:
    assert shared_container_tier({"writes": root}, login_tiers) == root


@pytest.mark.usefixtures("tree")
@pytest.mark.parametrize("root", ["never", "asked", "allowed"])
def test_each_owner_writes_at_their_own_tier_whatever_the_roots(root: str) -> None:
    section = _staged(root, LOGIN_TIERS)

    writer = posture_store.write_verdict(section, TARGET, owner=WRITER)
    asker = posture_store.write_verdict(section, TARGET, owner=ASKER)
    reader = posture_store.write_verdict(section, TARGET, owner=READER)
    stranger = posture_store.write_verdict(section, TARGET, owner=STRANGER)

    assert (writer.allowed, writer.position) == (True, "allowed")
    assert (asker.allowed, asker.position) == (True, "asked")
    assert (reader.allowed, reader.reason) == (False, "tier_never")
    assert (stranger.allowed, stranger.reason) == (False, "owner_unknown")


@pytest.mark.usefixtures("tree")
def test_a_root_that_allows_does_not_arm_logins_that_do_not() -> None:
    section = _staged("allowed", {READER: "never"})

    assert section["writes"] == "never"
    verdict = posture_store.write_verdict(section, TARGET, owner=READER)
    assert (verdict.allowed, verdict.reason) == (False, "tier_never")
    assert not posture_store.backstop_verdict(section).allowed
