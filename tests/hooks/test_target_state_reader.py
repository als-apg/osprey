"""Tests for the stdlib-only control-context reader ``osprey_target_state``.

This module is imported by the hooks rather than invoked as a script, so it is
tested by direct import — the ``osprey_hook_log`` precedent.

The whole contract under test is "never surprise the caller": every failure mode
must arrive as the same baseline-fallback marker, nothing must ever raise, and a
record this reader accepts must be one ``osprey_connectors.control_context``
would accept too. The tests lean on two seams instead of on a real deployment:
``resolve_state_dir`` (pointed at ``tmp_path``) and ``_is_process_alive`` (so a
server report can be made live or dead without spawning anything).
"""

from __future__ import annotations

import json

import pytest

import osprey.templates.claude_code.claude.hooks.osprey_target_state as reader
from osprey_connectors.workspace import DEFAULT_AGENT_DATA_BASE_DIR
from osprey_connectors_tests._harness import pin_identity, state_dir_under

# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    """Point the reader at an empty temp state directory.

    Shaped like the real one — one identity's directory under
    ``control_target`` — rather than at the parent of it, so a test that lists
    the directory or glob-matches reports in it sees what a deployment holds.
    """
    pin_identity(monkeypatch)
    directory = state_dir_under(tmp_path)
    directory.mkdir(parents=True)
    monkeypatch.setattr(reader, "resolve_state_dir", lambda hook_input=None: str(directory))
    return directory


@pytest.fixture
def unstamped(monkeypatch):
    """A process the web terminal did not stamp with an agent-data root."""
    monkeypatch.delenv(reader.AGENT_DATA_ROOT_ENV_VAR, raising=False)


@pytest.fixture
def alive_everything(monkeypatch):
    """Treat every PID as alive unless a test says otherwise."""
    monkeypatch.setattr(reader, "_is_process_alive", lambda pid: True)


def write_record(directory, **overrides):
    """Write a well-formed control-context record, with overrides applied."""
    record = {
        "schema": 1,
        "owner": {"kind": "web_terminal", "pid": 4242, "port": 8080},
        "target": "va",
        "generation": 3,
        "posture": {},
        "last_switch": None,
    }
    record.update(overrides)
    path = directory / reader.RECORD_FILENAME
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def write_report(directory, server_pid, **overrides):
    """Write one controls server's report, with overrides applied."""
    report = {
        "server_pid": server_pid,
        "session": None,
        "applied_target": "va",
        "applied_generation": 3,
        "targets": {
            "live": {
                "label": "Example storage ring",
                "endpoint": "epics://",
                "target_kind": "real",
            },
            "va": {
                "label": "Virtual accelerator",
                "endpoint": "pva://vasrv",
                "target_kind": "virtual",
            },
        },
    }
    report.update(overrides)
    path = directory / f"server_{server_pid}.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# happy path
# ---------------------------------------------------------------------------


def test_happy_path_returns_the_records_target_and_generation(state_dir):
    write_record(state_dir)

    result = reader.read_target()

    assert not reader.is_baseline(result)
    assert result["fallback"] is None
    assert result["reason"] is None
    assert result["target"] == "va"
    assert result["generation"] == 3


def test_result_always_carries_all_four_contract_keys(state_dir):
    write_record(state_dir)
    resolved = reader.read_target()

    for result in (resolved, reader.baseline_result()):
        assert set(result) == {"target", "generation", "fallback", "reason"}


def test_one_record_answers_every_reader_in_the_deployment(state_dir):
    """No pid ancestry, no per-session selection: one file, one answer."""
    write_record(state_dir, target="live", generation=9)

    assert reader.read_target()["target"] == "live"
    assert reader.read_record()["generation"] == 9


def test_read_record_carries_only_what_a_hook_answers_from(state_dir):
    """Ownership is the owner's business and convergence is nobody's here."""
    write_record(state_dir, posture={"live": "sandbox"})

    record = reader.read_record()

    assert set(record) == {"target", "generation", "posture"}


def test_generation_zero_is_a_real_generation(state_dir):
    write_record(state_dir, generation=0)

    assert reader.read_target()["generation"] == 0


# ---------------------------------------------------------------------------
# degraded records
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("state_dir")
def test_absent_record_yields_baseline_marker():
    result = reader.read_target()

    assert reader.is_baseline(result)
    assert result["reason"] == reader.REASON_NO_STATE
    assert result["target"] is None
    assert result["generation"] is None


def test_missing_state_directory_yields_baseline_marker(tmp_path, monkeypatch):
    missing = tmp_path / "nowhere" / "control_target"
    monkeypatch.setattr(reader, "resolve_state_dir", lambda hook_input=None: str(missing))

    assert reader.read_target()["reason"] == reader.REASON_NO_STATE


def test_unresolvable_repo_root_yields_baseline_marker(monkeypatch):
    monkeypatch.setattr(reader, "resolve_state_dir", lambda hook_input=None: None)

    assert reader.is_baseline(reader.read_target())
    assert reader.read_record() is None


def test_corrupt_json_is_unreadable(state_dir):
    (state_dir / reader.RECORD_FILENAME).write_text("{not json", encoding="utf-8")

    assert reader.read_target()["reason"] == reader.REASON_UNREADABLE
    assert reader.read_record() is None


def test_non_dict_payload_is_unreadable(state_dir):
    (state_dir / reader.RECORD_FILENAME).write_text("[1, 2, 3]", encoding="utf-8")

    assert reader.read_target()["reason"] == reader.REASON_UNREADABLE


@pytest.mark.parametrize("schema", [2, 0, "1", None, True])
def test_a_schema_this_reader_does_not_know_is_no_record(state_dir, schema):
    """Hooks and record are regenerated together; there is no migration path."""
    write_record(state_dir, schema=schema)

    assert reader.read_record() is None
    assert reader.read_target()["reason"] == reader.REASON_UNREADABLE


def test_a_record_without_a_schema_is_no_record(state_dir):
    (state_dir / reader.RECORD_FILENAME).write_text(
        json.dumps({"target": "va", "generation": 1}), encoding="utf-8"
    )

    assert reader.read_record() is None


@pytest.mark.parametrize("target", ["ring", "", None, "VA", 7])
def test_a_target_outside_the_vocabulary_is_no_record(state_dir, target):
    write_record(state_dir, target=target)

    assert reader.read_record() is None
    assert reader.read_target()["reason"] == reader.REASON_UNREADABLE


@pytest.mark.parametrize("generation", [-1, "3", None, True, 1.5])
def test_an_unusable_generation_is_no_record(state_dir, generation):
    """The identity trio is all-or-nothing: a pinned write needs the number."""
    write_record(state_dir, generation=generation)

    assert reader.read_record() is None


def test_unknown_extra_fields_are_tolerated(state_dir):
    write_record(state_dir, unexpected={"from": "a later version"})

    assert reader.read_target()["target"] == "va"


def test_parse_record_accepts_text_and_bytes():
    payload = {"schema": 1, "target": "live", "generation": 2}

    assert reader.parse_record(json.dumps(payload))["target"] == "live"
    assert reader.parse_record(json.dumps(payload).encode())["target"] == "live"
    assert reader.parse_record(b"\xff\xfe not utf-8") is None


def test_an_exploding_state_dir_still_returns_the_marker(monkeypatch):
    def boom(_hook_input=None):
        raise RuntimeError("state dir resolution blew up")

    monkeypatch.setattr(reader, "resolve_state_dir", boom)

    assert reader.is_baseline(reader.read_target())
    assert reader.read_record() is None
    assert reader.read_target_view() is None


def test_is_baseline_tolerates_non_dict_input():
    for value in (None, "baseline", 0, []):
        assert reader.is_baseline(value) is True


def test_selected_target_tolerates_any_shape():
    assert reader.selected_target({"target": " va "}) == "va"
    assert reader.selected_target({"target": ""}) is None
    assert reader.selected_target({}) is None
    assert reader.selected_target(None) is None


# ---------------------------------------------------------------------------
# how a target is spoken of
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("alive_everything")
def test_view_folds_the_live_servers_metadata_onto_the_record(state_dir):
    write_record(state_dir)
    write_report(state_dir, 5150)

    view = reader.read_target_view()

    assert view["target"] == "va"
    assert reader.target_metadata(view, "va") == {
        "label": "Virtual accelerator",
        "endpoint": "pva://vasrv",
        "target_kind": "virtual",
    }
    assert reader.target_metadata(view, "live")["target_kind"] == "real"


@pytest.mark.usefixtures("alive_everything")
def test_view_without_a_record_is_no_view(state_dir):
    write_report(state_dir, 5150)

    assert reader.read_target_view() is None


def _status(root, pid, tgid):
    """Lay down ``<root>/<pid>/status`` as the kernel words the two lines read."""
    directory = root / str(pid)
    directory.mkdir()
    (directory / "status").write_bytes(f"Name:\tosprey\nTgid:\t{tgid}\nPid:\t{pid}\n".encode())


@pytest.fixture
def signalled(tmp_path, monkeypatch):
    """Every PID answers ``os.kill``; returns the ``/proc`` the reader now consults."""
    monkeypatch.setattr(reader.os, "kill", lambda _pid, _sig: None)
    monkeypatch.setattr(reader, "_PROC_ROOT", str(tmp_path))
    return tmp_path


def test_a_thread_of_a_process_is_not_a_process(signalled):
    _status(signalled, 424, tgid=193)

    assert reader._is_process_alive(424) is False


def test_a_thread_group_leader_is_a_process(signalled):
    _status(signalled, 193, tgid=193)

    assert reader._is_process_alive(193) is True


def test_a_thread_we_may_not_signal_is_not_a_process(signalled, monkeypatch):
    def denied(pid, _sig):
        raise PermissionError(pid)

    monkeypatch.setattr(reader.os, "kill", denied)
    _status(signalled, 424, tgid=193)

    assert reader._is_process_alive(424) is False


@pytest.mark.usefixtures("signalled")
def test_without_proc_the_kernels_answer_stands():
    assert reader._is_process_alive(424) is True


@pytest.mark.parametrize(
    "status",
    [b"", b"Name:\tosprey\n", b"Tgid:\n", b"Tgid:\tnot-a-number\n", b"\xff\xfe\n"],
    ids=["empty", "no-tgid-line", "no-value", "not-a-number", "not-text"],
)
def test_a_status_that_says_nothing_leaves_the_kernels_answer(signalled, status):
    (signalled / "424").mkdir()
    (signalled / "424" / "status").write_bytes(status)

    assert reader._is_process_alive(424) is True


def test_a_dead_servers_report_does_not_speak(state_dir, monkeypatch):
    write_record(state_dir)
    write_report(state_dir, 5151)
    monkeypatch.setattr(reader, "_is_process_alive", lambda pid: False)

    view = reader.read_target_view()

    assert view["targets"] == {}
    assert reader.target_metadata(view, "va") is None


def test_a_dead_servers_report_is_never_deleted(state_dir, monkeypatch):
    write_record(state_dir)
    path = write_report(state_dir, 5152)
    monkeypatch.setattr(reader, "_is_process_alive", lambda pid: False)

    reader.read_target_view()

    assert path.exists()


def test_a_live_report_answers_past_a_dead_one(state_dir, monkeypatch):
    write_record(state_dir)
    write_report(state_dir, 100, targets={"va": {"label": "dead"}})
    write_report(state_dir, 200, targets={"va": {"label": "live"}})
    monkeypatch.setattr(reader, "_is_process_alive", lambda pid: int(pid) == 200)

    view = reader.read_target_view()

    assert reader.target_metadata(view, "va")["label"] == "live"


@pytest.mark.usefixtures("alive_everything")
def test_a_corrupt_report_does_not_hide_a_good_sibling(state_dir):
    write_record(state_dir)
    (state_dir / "server_100.json").write_text("{not json", encoding="utf-8")
    write_report(state_dir, 200)

    assert reader.target_metadata(reader.read_target_view(), "va")["endpoint"] == "pva://vasrv"


@pytest.mark.usefixtures("alive_everything")
def test_a_report_with_no_metadata_yet_is_passed_over(state_dir):
    write_record(state_dir)
    write_report(state_dir, 100, targets={})
    write_report(state_dir, 200)

    assert reader.target_metadata(reader.read_target_view(), "va") is not None


@pytest.mark.usefixtures("alive_everything")
def test_unrelated_files_in_the_directory_are_ignored(state_dir):
    write_record(state_dir)
    (state_dir / "server_notapid.json").write_text("{}", encoding="utf-8")
    (state_dir / "write_approval_abc.json").write_text("{}", encoding="utf-8")
    (state_dir / "notes.txt").write_text("hello", encoding="utf-8")

    view = reader.read_target_view()

    assert view["targets"] == {}


def test_target_metadata_degrades_rather_than_raising():
    assert reader.target_metadata(None, "va") is None
    assert reader.target_metadata({"targets": "nope"}, "va") is None
    assert reader.target_metadata({"targets": {"va": "nope"}}, "va") is None
    assert reader.target_metadata({"target": "va"}, "va") is None


# ---------------------------------------------------------------------------
# the record's posture field: parsed, never decided on
# ---------------------------------------------------------------------------
#
# ``recorded_posture``/``target_posture`` are retired with the rest of the
# pre-switch posture functions; the parser they read through is kept, so its
# filter is pinned here through ``read_record``. What the field may NOT do — refuse
# a write while the switch is on — is the case table's rows
# ``recorded-sandbox-switch-on``, ``recorded-sandbox-other-target`` and
# ``tree-recorded-sandbox``, driven through the twin by test_write_verdict_twin.py.


def _recorded():
    record = reader.read_record()
    return record["posture"] if record is not None else {}


def test_the_record_carries_its_narrowings(state_dir):
    write_record(state_dir, posture={"live": "sandbox"})

    assert _recorded() == {"live": "sandbox"}


def test_the_interim_sandbox_reader_is_retired():
    """``target_sandboxed`` read the old narrowing as a refusal; nothing may now."""
    assert not hasattr(reader, "target_sandboxed")
    assert "target_sandboxed" not in reader.__all__


_RETIRED_POSTURE_NAMES = (
    "effective_writes_for",
    "most_restrictive_posture",
    "recorded_posture",
    "target_posture",
    "type_posture",
    "writes_posture",
)


@pytest.mark.parametrize("name", _RETIRED_POSTURE_NAMES)
def test_the_pre_switch_posture_functions_are_retired(name):
    """One verdict decides a write: :func:`write_verdict`, twin of the package's."""
    assert not hasattr(reader, name)
    assert name not in reader.__all__


def test_a_bare_sandbox_string_narrows_every_target(state_dir):
    write_record(state_dir, posture="sandbox")

    assert _recorded() == dict.fromkeys(reader.CONTROL_TARGETS, "sandbox")


@pytest.mark.parametrize("value", ["writes", "", "off", 1, None, [], {"va": "writes"}])
def test_nothing_but_sandbox_survives_the_posture_filter(state_dir, value):
    """The writes posture is the absence of an entry; nothing here can widen."""
    write_record(state_dir, posture=value)

    assert _recorded() == {}


def test_a_non_string_posture_key_is_dropped(state_dir):
    (state_dir / reader.RECORD_FILENAME).write_text(
        '{"schema": 1, "target": "va", "generation": 1, "posture": {"7": "sandbox"}}',
        encoding="utf-8",
    )

    assert _recorded() == {"7": "sandbox"}


# ---------------------------------------------------------------------------
# posture_unknown: fail-closed before the record exists
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("state_dir", "unstamped")
def test_posture_unknown_when_unstamped_and_no_record():
    """A bare ``claude`` on a deployment nobody has started yet is refused."""
    assert reader.posture_unknown() is True


@pytest.mark.usefixtures("unstamped")
def test_posture_known_once_the_record_exists(state_dir):
    write_record(state_dir)

    assert reader.posture_unknown() is False


@pytest.mark.usefixtures("unstamped")
def test_posture_unknown_when_the_record_cannot_be_read(state_dir):
    (state_dir / reader.RECORD_FILENAME).write_text("{not json", encoding="utf-8")

    assert reader.posture_unknown() is True


@pytest.mark.usefixtures("state_dir")
def test_a_stamped_root_is_never_unknown(monkeypatch, tmp_path):
    """The stamp IS the evidence that this reader is looking where writes land."""
    monkeypatch.setenv(reader.AGENT_DATA_ROOT_ENV_VAR, str(tmp_path))

    assert reader.posture_unknown() is False


@pytest.mark.usefixtures("state_dir", "unstamped")
def test_posture_unknown_does_not_ask_for_a_session_key(monkeypatch):
    """The session key indexes nothing; it cannot make a refusal appear."""
    monkeypatch.delenv(reader.POSTURE_SESSION_ENV_VAR, raising=False)
    assert reader.posture_unknown() is True

    monkeypatch.setenv(reader.POSTURE_SESSION_ENV_VAR, "web-1")
    assert reader.posture_unknown() is True


def test_session_key_is_the_audit_id(monkeypatch):
    monkeypatch.setenv(reader.POSTURE_SESSION_ENV_VAR, "  web-1  ")
    assert reader.session_key() == "web-1"

    monkeypatch.setenv(reader.POSTURE_SESSION_ENV_VAR, "   ")
    assert reader.session_key() is None


# ---------------------------------------------------------------------------
# the write verdict and the tier
# ---------------------------------------------------------------------------
#
# ``effective_writes_for`` is retired; :func:`write_verdict` is the one verdict
# and the case table drives it. Each removed case and the row that covers it:
#
# * the deployment ceiling            -> ``tier-never``, ``tier-absent-unarmed``
# * a switch left off                 -> ``switch-off``, ``switch-other-target``
# * the switch is no session's        -> ``allow-live``, ``switch-other-target``
#   (the verdict reads no session key)
# * an old sandbox narrowing, switch on -> ``recorded-sandbox-switch-on``
# * no record                         -> ``record-missing``
# * an unreadable record              -> ``record-corrupt``
# * work that belongs to no owner     -> ``dispatch-host-no-owner`` (the verdict
#   refuses ``owner_unscheduled`` where the retired clause read the ceiling alone)
# * a read-only run                   -> ``readonly-run``
# * an unidentified target            -> ``target-null``
#
# The retired ``writes_enabled`` leaves are read by neither side: the case
# table's ``tier-absent-old-armed-*`` rows drive both.


def test_the_tier_key_decides_when_present():
    assert reader.tier_writes({"writes": "allowed"}) == reader.TIER_ALLOWED
    assert reader.tier_writes({"writes": "allowed", "writes_enabled": False}) == (
        reader.TIER_ALLOWED
    )
    assert reader.tier_writes({"writes": "never", "writes_enabled": True}) == reader.TIER_NEVER


@pytest.mark.parametrize(
    ("value", "word", "arms"),
    [
        ("never", "never", False),
        ("asked", "asked", True),
        ("allowed", "allowed", True),
        # The switch's retired word is no tier word.
        ("on", "never", False),
        ("Asked", "never", False),
        (True, "never", False),
        (None, "never", False),
    ],
    ids=repr,
)
def test_the_tier_has_three_words_and_two_of_them_arm(value, word, arms):
    assert reader.tier_writes({"writes": value}) == word
    assert reader.tier_allows({"writes": value}) is arms


def test_the_tier_constants_are_the_three_words():
    assert (reader.TIER_NEVER, reader.TIER_ASKED, reader.TIER_ALLOWED) == (
        "never",
        "asked",
        "allowed",
    )


@pytest.mark.parametrize(
    ("value", "parsed"),
    [
        ({"live": "asked", "va": "allowed"}, {"live": "asked", "va": "allowed"}),
        # The retired spelling reads as the prompting position, never the free one.
        ({"live": "on"}, {"live": "asked"}),
        ({"live": "off", "va": "ON", "standin": True}, {}),
        ({"unknown-machine": "allowed"}, {"unknown-machine": "allowed"}),
        ({7: "asked"}, {}),
        ("on", {}),
        (None, {}),
    ],
    ids=repr,
)
def test_parse_switch_keeps_the_arming_words(value, parsed):
    assert reader.parse_switch(value) == parsed


@pytest.mark.parametrize(
    ("record", "target", "position"),
    [
        ({"switch": {"live": "asked"}}, "live", "asked"),
        ({"switch": {"live": "allowed"}}, "live", "allowed"),
        ({"switch": {"live": "on"}}, "live", "asked"),
        ({"switch": {"live": "ON"}}, "live", "off"),
        ({"switch": {"va": "allowed"}}, "live", "off"),
        ({"switch": {}}, "live", "off"),
        ({"switch": None}, "live", "off"),
        ({"target": "live"}, "live", "off"),
        ({"switch": {"live": "allowed"}}, None, "off"),
        ({"switch": {"live": "allowed"}}, ["live"], "off"),
        (None, "live", "off"),
    ],
    ids=repr,
)
def test_switch_position_answers_a_word_and_never_raises(record, target, position):
    assert reader.switch_position(record, target) == position


def test_is_readonly_run_is_a_value_comparison(monkeypatch):
    monkeypatch.setenv(reader.EXECUTION_MODE_ENV_VAR, reader.SANDBOX_MODE)
    assert reader.is_readonly_run() is True

    monkeypatch.setenv(reader.EXECUTION_MODE_ENV_VAR, "readwrite")
    assert reader.is_readonly_run() is False


# ---------------------------------------------------------------------------
# path contract
# ---------------------------------------------------------------------------


def test_paths_anchor_on_repo_root_and_agent_data(monkeypatch, tmp_path):
    """Root, state directory, identity, filename — the whole derivation, spelled out.

    The identity is pinned because this is the test that spells the hops
    literally: unpinned, the last one is whatever account runs pytest, which
    states nothing about the layout.
    """
    monkeypatch.delenv(reader.AGENT_DATA_ROOT_ENV_VAR, raising=False)
    monkeypatch.delenv(reader.CONTROL_CONTEXT_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(reader, "get_repo_root", lambda hook_input=None: str(tmp_path))
    identity = pin_identity(monkeypatch)

    expected = tmp_path / DEFAULT_AGENT_DATA_BASE_DIR / "control_target" / identity
    assert reader.resolve_state_dir() == str(expected)
    assert reader.record_path() == str(expected / "control_context.json")
    assert reader.STATE_DIR_NAME == "control_target"
    assert reader.RECORD_FILENAME == "control_context.json"
    assert reader.REPORT_FILE_GLOB == "server_*.json"


def test_the_container_bind_replaces_the_derivation_whole(monkeypatch, tmp_path):
    """A bound directory is already one identity's; nothing is appended to it.

    The bind is what a multi-user container carries, and the hop it replaces is
    the one it has already made: appending the identity again would put the hook
    one directory below the record its own web terminal wrote.
    """
    bind = tmp_path / "bound"
    monkeypatch.setenv(reader.CONTROL_CONTEXT_DIR_ENV_VAR, str(bind))
    monkeypatch.setenv(reader.AGENT_DATA_ROOT_ENV_VAR, str(tmp_path / "ignored"))
    pin_identity(monkeypatch)

    assert reader.resolve_state_dir() == str(bind)
    assert reader.record_path() == str(bind / "control_context.json")


def test_the_stamped_root_wins_over_the_derivation(monkeypatch, tmp_path):
    monkeypatch.setenv(reader.AGENT_DATA_ROOT_ENV_VAR, str(tmp_path / "stamped"))
    monkeypatch.setattr(reader, "get_repo_root", lambda hook_input=None: str(tmp_path))

    assert reader.agent_data_root() == str(tmp_path / "stamped")


def test_resolve_state_dir_returns_none_when_repo_root_is_empty(monkeypatch):
    monkeypatch.delenv(reader.AGENT_DATA_ROOT_ENV_VAR, raising=False)
    monkeypatch.setattr(reader, "get_repo_root", lambda hook_input=None: "")

    assert reader.resolve_state_dir() is None
    assert reader.record_path() is None


def test_module_imports_no_third_party_dependencies():
    """Hooks run outside the venv: every guaranteed path must be stdlib only."""
    import ast
    from pathlib import Path

    source = Path(reader.__file__).read_text()
    tree = ast.parse(source)

    # Only unguarded, module-level imports count: the one osprey import is
    # deliberately inside a try/except with a literal fallback.
    top_level_roots = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            top_level_roots.add(node.module.split(".")[0])

    # `osprey_hook_log` is the sibling helper; everything else must be stdlib.
    assert top_level_roots <= {
        "__future__",
        "json",
        "os",
        "sys",
        "osprey_hook_log",
    }, top_level_roots
