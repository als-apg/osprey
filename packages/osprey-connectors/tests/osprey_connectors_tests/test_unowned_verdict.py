"""The verdict a process that serves any owner is judged by before one is bound."""

import pytest

from osprey_connectors import posture_store
from osprey_connectors.posture_store import serves_any_owner, unowned_verdict
from osprey_connectors_tests._harness._control_context_fixtures import isolate_verdict_environment
from osprey_connectors_tests._write_fakes import ARMED_SECTION as SECTION
from osprey_connectors_tests._write_fakes import ARMED_TARGET as TARGET


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    isolate_verdict_environment(monkeypatch, tmp_path / "agent-data")


@pytest.fixture
def tree(monkeypatch, tmp_path):
    tree = tmp_path / "shared" / posture_store.STATE_DIR_NAME
    tree.mkdir(parents=True)
    (tree / posture_store.CONTROL_TREE_MARKER_NAME).write_text("provisioned\n", encoding="utf-8")
    monkeypatch.setenv(posture_store.CONTROL_CONTEXT_TREE_ENV_VAR, str(tree))
    return tree


def test_it_allows_when_the_run_the_tier_and_the_target_do():
    verdict = unowned_verdict(SECTION, TARGET)

    assert verdict.allowed is True
    assert verdict.reason is None
    assert verdict.target == TARGET
    assert verdict.position is None


def test_it_refuses_a_readonly_run_first(monkeypatch):
    monkeypatch.setenv("OSPREY_EXECUTION_MODE", "readonly")

    assert unowned_verdict({"writes": "never"}, None).reason == "readonly_run"


def test_it_refuses_a_tier_that_never_writes():
    assert unowned_verdict({"writes": "never"}, TARGET).reason == "tier_never"


@pytest.mark.parametrize("target", [None, "no-such-machine"])
def test_it_refuses_a_target_that_does_not_resolve(target):
    assert unowned_verdict(SECTION, target).reason == "target_unknown"


@pytest.mark.usefixtures("tree")
def test_it_reads_no_record_and_asks_no_owner():
    """Nobody is bound and no record exists: neither is asked."""
    assert unowned_verdict(SECTION, TARGET).allowed is True


def test_a_host_serves_its_own_login():
    assert serves_any_owner() is False


@pytest.mark.usefixtures("tree")
def test_a_process_holding_the_tree_with_nobody_bound_serves_any_owner():
    assert serves_any_owner() is True


@pytest.mark.usefixtures("tree")
def test_a_bound_owner_is_the_one_served():
    with posture_store.bind_owner({posture_store.RESERVED_OWNER_KWARG: "alice"}):
        assert serves_any_owner() is False


@pytest.mark.usefixtures("tree")
def test_a_stamped_owner_is_the_one_served(monkeypatch):
    monkeypatch.setenv(posture_store.CONTROL_OWNER_ENV_VAR, "alice")

    assert serves_any_owner() is False


@pytest.mark.usefixtures("tree")
def test_a_process_that_keeps_to_its_stamped_owner_serves_no_other(monkeypatch):
    """A connector-host child: nobody stamped, a tree bound, and no call will bind one."""
    monkeypatch.setattr(posture_store, "_keeps_to_stamped_owner", False)
    assert serves_any_owner() is True

    posture_store.keep_to_stamped_owner()

    assert serves_any_owner() is False


@pytest.mark.usefixtures("tree")
def test_a_dispatch_run_for_no_login_serves_nobody(monkeypatch):
    monkeypatch.setenv(posture_store.DISPATCH_RUN_ENV_VAR, "1")

    assert serves_any_owner() is False
