"""Tests for the approval hook's dispatch-context guard.

In headless dispatch runs the worker sets ``OSPREY_DISPATCH_RUN=1``. The
approval hook must then never emit an explicit ``permissionDecision: allow``
— CLI hook aggregation is not deny-dominates, so an explicit allow would
override the dispatch worker's per-trigger allowlist hook. Ask output is
unaffected: it falls through to the worker's context-aware ``can_use_tool``
backstop, which decides.
"""

DISPATCH_HOOK_CONFIG = {
    "server_prefixes": ["mcp__controls__"],
    "framework_prefixes": ["mcp__controls__"],
    "approval_prefixes": ["mcp__controls__"],
}

WRITE_INPUT = {"operations": [{"channel": "TEST:PV", "value": 1.0}]}


def _decision(result) -> str | None:
    if result is None:
        return None
    return result.get("hookSpecificOutput", {}).get("permissionDecision")


def test_allow_path_emits_no_decision_in_dispatch_context(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """approval.enabled=false normally emits explicit allow — not under dispatch."""
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    config = make_config({"approval": {"enabled": False}, "control_system": {"writes": "allowed"}})

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__archiver_read",
        {"channels": ["TEST:PV"]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DISPATCH_HOOK_CONFIG,
    )

    # No decision (empty/none output) — never an explicit allow
    assert _decision(result) is None


def test_allow_path_unchanged_outside_dispatch_context(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """Without the env var the explicit allow is preserved (web-terminal behavior)."""
    monkeypatch.delenv("OSPREY_DISPATCH_RUN", raising=False)
    config = make_config({"approval": {"enabled": False}, "control_system": {"writes": "allowed"}})

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__archiver_read",
        {"channels": ["TEST:PV"]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DISPATCH_HOOK_CONFIG,
    )

    assert _decision(result) == "allow"


def test_skip_policy_emits_no_decision_in_dispatch_context(
    tmp_path, hook_runner, make_config, monkeypatch
):
    """Per-tool policy 'skip' is the other explicit-allow path — also guarded."""
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    config = make_config(
        {
            "approval": {
                "enabled": True,
                "default_policy": "always",
                "tools": {"archiver_read": "skip"},
            },
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__archiver_read",
        {"channels": ["TEST:PV"]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DISPATCH_HOOK_CONFIG,
    )

    assert _decision(result) is None


def test_ask_path_still_asks_in_dispatch_context(tmp_path, hook_runner, make_config, monkeypatch):
    """The approval ask-gate for writes is untouched by the dispatch guard.

    The job is scheduled the way the dispatcher stamps it, with its owner's
    switch on for the target: an unscheduled job's write is refused by the
    write verdict and deferred before any prompt.
    """
    from osprey_connectors_tests._harness import pin_identity, write_control_context

    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    monkeypatch.setenv("OSPREY_CONTROL_OWNER", pin_identity(monkeypatch))
    write_control_context(tmp_path / "var" / "agent_data", target="va", switch={"va": "on"})
    config = make_config(
        {
            "approval": {
                "enabled": True,
                "default_policy": "selective",
                "requires_approval": ["channel_write", "execute"],
            },
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__channel_write",
        WRITE_INPUT,
        config_path=config,
        cwd=tmp_path,
        hook_config=DISPATCH_HOOK_CONFIG,
    )

    assert _decision(result) == "ask"


def test_refuse_policy_denies_in_dispatch_context(tmp_path, hook_runner, make_config, monkeypatch):
    """A refused action is an explicit deny in a dispatch run as well.

    The worker's backstop allows a trigger-listed tool, so only an explicit
    deny from this hook keeps a dispatch run to the interactive session's rule,
    read from the same key.
    """
    monkeypatch.setenv("OSPREY_DISPATCH_RUN", "1")
    config = make_config(
        {
            "approval": {
                "enabled": True,
                "default_policy": "always",
                "tools": {"archiver_read": "refuse"},
            },
            "control_system": {"writes": "allowed"},
        }
    )

    result = hook_runner(
        "osprey_approval.py",
        "mcp__controls__archiver_read",
        {"channels": ["TEST:PV"]},
        config_path=config,
        cwd=tmp_path,
        hook_config=DISPATCH_HOOK_CONFIG,
    )

    assert _decision(result) == "deny"
