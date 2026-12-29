"""The request store: files split by writer, compare-and-set per side, the join rule."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from osprey.settings_changes.model import (
    Decision,
    DecisionState,
    DraftedBy,
    Line,
    RequesterState,
    line_hash,
)
from osprey.settings_changes.store import (
    ADMINS_ENV,
    CHANGES_DIR,
    DECISIONS_DIR,
    STORE_ROOT_ENV,
    RequestStore,
    Side,
    StoreRefused,
    admins_from,
    tray_available,
)

TOOL = "approval.tools.request_push"
OTHER = "approval.tools.request_pull"
SENT = RequesterState.SENT
ACCEPTED = DecisionState.ACCEPTED


def _line(handle: str = TOOL, old="always", new="skip", **kw) -> Line:
    return Line.draft(handle, old, new, marks=kw.pop("marks", {"loosens"}), **kw)


@pytest.fixture
def alice(tmp_path: Path) -> RequestStore:
    return RequestStore(tmp_path, "alice")


@pytest.fixture
def admin(tmp_path: Path) -> RequestStore:
    return RequestStore(tmp_path, "carol", admin=True)


def _send_two(store: RequestStore):
    store.put_line("alice", _line(TOOL), by=DraftedBy.PERSON)
    store.put_line("alice", _line(OTHER), by=DraftedBy.PERSON)
    return store.send("alice")


# ---------------------------------------------------------------------------
# The tray


class TestTray:
    def test_staged_lines_are_a_draft_request_in_the_login_directory(self, alice, tmp_path):
        staged = alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        draft = alice.draft("alice")
        assert draft is not None and draft.sender == "alice"
        assert draft.lines == (staged,)
        assert staged.state is RequesterState.DRAFT
        files = list((tmp_path / CHANGES_DIR / "alice").glob("*.json"))
        assert [f.stem for f in files] == [draft.id]
        assert json.loads(files[0].read_text())["schema"] == 1

    def test_staging_an_equal_value_removes_the_line(self, alice):
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        assert alice.put_line("alice", _line(new="always"), by=DraftedBy.PERSON) is None
        assert alice.draft("alice") is None

    def test_staging_an_equal_value_on_an_empty_tray_writes_nothing(self, alice, tmp_path):
        assert alice.put_line("alice", _line(new="always"), by=DraftedBy.PERSON) is None
        assert list((tmp_path / CHANGES_DIR / "alice").glob("*.json")) == []

    def test_a_second_edit_to_one_handle_merges(self, alice):
        alice.put_line("alice", _line(new="skip"), by=DraftedBy.PERSON)
        merged = alice.put_line("alice", _line(new="never", reason="why"), by=DraftedBy.PERSON)
        draft = alice.draft("alice")
        assert len(draft.lines) == 1
        assert merged.new == "never" and merged.old == "always" and merged.reason == "why"

    def test_a_merge_keeps_the_reason_unless_a_new_one_is_given(self, alice):
        alice.put_line("alice", _line(reason="first"), by=DraftedBy.PERSON)
        merged = alice.put_line("alice", _line(new="never"), by=DraftedBy.ASSISTANT)
        assert merged.reason == "first"

    def test_a_panel_token_merge_marks_the_line_drafted_by_the_assistant(self, alice):
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        merged = alice.put_line("alice", _line(new="never"), by=DraftedBy.ASSISTANT)
        assert merged.drafted_by is DraftedBy.ASSISTANT

    def test_an_operator_merge_keeps_whatever_the_line_had(self, alice):
        alice.put_line("alice", _line(), by=DraftedBy.ASSISTANT)
        merged = alice.put_line("alice", _line(new="never", reason="mine"), by=DraftedBy.PERSON)
        assert merged.drafted_by is DraftedBy.ASSISTANT
        alice.put_line("alice", _line(OTHER), by=DraftedBy.PERSON)
        again = alice.put_line("alice", _line(OTHER, new="never"), by=DraftedBy.PERSON)
        assert again.drafted_by is DraftedBy.PERSON

    def test_a_new_line_is_drafted_by_the_writer(self, alice):
        staged = alice.put_line("alice", _line(by=DraftedBy.PERSON), by=DraftedBy.ASSISTANT)
        assert staged.drafted_by is DraftedBy.ASSISTANT

    def test_remove_line(self, alice):
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        alice.put_line("alice", _line(OTHER), by=DraftedBy.PERSON)
        assert alice.remove_line("alice", TOOL) is True
        assert alice.remove_line("alice", TOOL) is False
        assert [line.id for line in alice.draft("alice").lines] == [OTHER]
        assert alice.remove_line("alice", OTHER) is True
        assert alice.draft("alice") is None

    def test_send_turns_the_draft_into_a_sent_request(self, alice):
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        sent = alice.send("alice", facts={TOOL: ({"file": "profile.yml:3"}, {"ok": True})})
        assert alice.draft("alice") is None
        assert [line.state for line in sent.lines] == [SENT]
        assert sent.lines[0].source_fact == {"file": "profile.yml:3"}
        (filed,) = alice.mine("alice")
        assert filed.request == sent and filed.state(TOOL) is SENT

    def test_the_next_staged_line_opens_a_new_draft(self, alice):
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        sent = alice.send("alice")
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        assert alice.draft("alice").id != sent.id

    def test_sending_nothing_is_refused(self, alice):
        with pytest.raises(StoreRefused) as caught:
            alice.send("alice")
        assert caught.value.code == "empty"


# ---------------------------------------------------------------------------
# Who may write and read what


class TestAccess:
    def test_a_regular_login_cannot_write_another_logins_directory(self, alice, tmp_path):
        for act in (
            lambda: alice.put_line("bob", _line(), by=DraftedBy.PERSON),
            lambda: alice.remove_line("bob", TOOL),
            lambda: alice.send("bob"),
            lambda: alice.clear_finished("bob"),
        ):
            with pytest.raises(StoreRefused) as caught:
                act()
            assert caught.value.code == "not_yours"
        assert not (tmp_path / CHANGES_DIR / "bob").exists()

    def test_a_regular_login_cannot_write_decisions(self, alice, tmp_path):
        sent = _send_two(alice)
        with pytest.raises(StoreRefused) as caught:
            alice.transition(Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, "alice")
        assert caught.value.code == "not_admin"
        with pytest.raises(StoreRefused):
            alice.send_and_accept("alice", TOOL, "alice")
        assert not (tmp_path / DECISIONS_DIR).exists()

    def test_a_regular_login_reads_only_its_own_requests(self, alice, tmp_path):
        bob = RequestStore(tmp_path, "bob")
        bob.put_line("bob", _line(), by=DraftedBy.PERSON)
        bob.send("bob")
        with pytest.raises(StoreRefused):
            alice.mine("bob")
        with pytest.raises(StoreRefused):
            alice.draft("bob")
        with pytest.raises(StoreRefused):
            alice.incoming()

    def test_an_admin_reads_every_request(self, alice, admin, tmp_path):
        _send_two(alice)
        bob = RequestStore(tmp_path, "bob")
        bob.put_line("bob", _line(), by=DraftedBy.PERSON)
        bob.send("bob")
        bob.put_line("bob", _line(OTHER), by=DraftedBy.PERSON)  # a draft is not incoming
        assert sorted(f.request.sender for f in admin.incoming()) == ["alice", "bob"]

    @pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "x" * 200])
    def test_names_that_are_not_store_names_are_refused(self, tmp_path, name):
        with pytest.raises(StoreRefused):
            RequestStore(tmp_path, name)


# ---------------------------------------------------------------------------
# Transitions and the join rule


class TestTransitions:
    def test_accept_prepare_and_open(self, alice, admin):
        sent = _send_two(alice)
        decision = admin.transition(
            Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, "carol", base_fact={"v": 1}
        )
        assert decision.line_hash == line_hash(sent.line(TOOL))
        preparing = admin.transition(
            Side.DECISION,
            sent.id,
            TOOL,
            ACCEPTED,
            DecisionState.PREPARING,
            "carol",
            branch="settings/x",
            preparing_since="2026-12-08T00:00:00Z",
        )
        assert preparing.branch == "settings/x"
        opened = admin.transition(
            Side.DECISION,
            sent.id,
            TOOL,
            DecisionState.PREPARING,
            DecisionState.IN_PULL_REQUEST,
            "carol",
            url="https://forge.example/pr/1",
        )
        assert opened.branch == "settings/x" and opened.by == "carol"
        (filed,) = alice.mine("alice")
        assert filed.state(TOOL) is DecisionState.IN_PULL_REQUEST
        assert filed.state(OTHER) is SENT

    def test_preparing_back_to_accepted_and_back_to_sent(self, alice, admin):
        sent = _send_two(alice)
        admin.transition(Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, "carol")
        prep = {"branch": "b", "preparing_since": "2026-12-08T00:00:00Z"}
        admin.transition(
            Side.DECISION, sent.id, TOOL, ACCEPTED, DecisionState.PREPARING, "carol", **prep
        )
        back = admin.transition(
            Side.DECISION, sent.id, TOOL, DecisionState.PREPARING, ACCEPTED, "carol"
        )
        assert back.state is ACCEPTED and back.branch is None
        admin.transition(
            Side.DECISION, sent.id, TOOL, ACCEPTED, DecisionState.PREPARING, "carol", **prep
        )
        voided = admin.transition(
            Side.DECISION, sent.id, TOOL, DecisionState.PREPARING, SENT, "carol"
        )
        assert voided is None
        assert alice.mine("alice")[0].state(TOOL) is SENT

    def test_a_url_the_model_rejects_is_a_refusal_and_writes_nothing(self, alice, admin):
        sent = _send_two(alice)
        admin.transition(Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, "carol")
        admin.transition(
            Side.DECISION,
            sent.id,
            TOOL,
            ACCEPTED,
            DecisionState.PREPARING,
            "carol",
            branch="b",
            preparing_since="2026-12-08T00:00:00Z",
        )
        with pytest.raises(StoreRefused) as caught:
            admin.transition(
                Side.DECISION,
                sent.id,
                TOOL,
                DecisionState.PREPARING,
                DecisionState.IN_PULL_REQUEST,
                "carol",
                url="ftp://forge.example/pr/1",
            )
        assert caught.value.code == "bad_move"
        assert alice.mine("alice")[0].state(TOOL) is DecisionState.PREPARING

    def test_a_compare_and_set_from_the_wrong_state_writes_nothing(self, alice, admin, tmp_path):
        sent = _send_two(alice)
        with pytest.raises(StoreRefused):
            admin.transition(
                Side.DECISION,
                sent.id,
                TOOL,
                ACCEPTED,
                DecisionState.PREPARING,
                "carol",
                branch="b",
                preparing_since="t",
            )
        assert not list((tmp_path / DECISIONS_DIR).rglob("*.json"))

    def test_an_accept_against_a_stale_hash_is_refused(self, alice, admin):
        sent = _send_two(alice)
        with pytest.raises(StoreRefused) as caught:
            admin.transition(
                Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, "carol", expected_hash="sha256:stale"
            )
        assert caught.value.code == "conflict"

    def test_moves_outside_the_flow_are_refused(self, alice, admin):
        sent = _send_two(alice)
        with pytest.raises(StoreRefused):
            admin.transition(
                Side.DECISION, sent.id, TOOL, SENT, DecisionState.IN_PULL_REQUEST, "carol"
            )
        with pytest.raises(StoreRefused):
            alice.transition(Side.REQUESTER, sent.id, TOOL, SENT, RequesterState.DRAFT, "alice")

    def test_concurrent_transitions_decide_once(self, alice, tmp_path):
        sent = _send_two(alice)
        results: list[str] = []
        barrier = threading.Barrier(8)

        def accept(i: int) -> None:
            store = RequestStore(tmp_path, f"admin{i}", admin=True)
            barrier.wait()
            try:
                store.transition(Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, f"admin{i}")
                results.append("ok")
            except StoreRefused:
                results.append("refused")

        threads = [threading.Thread(target=accept, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert results.count("ok") == 1 and results.count("refused") == 7

    def test_a_restart_sees_the_same_store(self, alice, admin, tmp_path):
        sent = _send_two(alice)
        admin.transition(Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, "carol")
        alice.put_line("alice", _line(OTHER, new="never"), by=DraftedBy.PERSON)
        again = RequestStore(tmp_path, "alice")
        assert again.mine("alice") == alice.mine("alice")
        assert again.mine("alice")[0].state(TOOL) is ACCEPTED
        assert again.draft("alice") == alice.draft("alice")
        admin_again = RequestStore(tmp_path, "carol", admin=True)
        admin_again.transition(
            Side.DECISION, sent.id, OTHER, SENT, DecisionState.DECLINED, "carol", reason="no"
        )
        assert again.mine("alice")[0].state(OTHER) is DecisionState.DECLINED


def _race_withdraw_and_accept(root: Path, request_id: str) -> dict[str, bool]:
    """Withdraw and accept one line at once, from two terminals' stores."""
    outcome: dict[str, bool] = {}
    barrier = threading.Barrier(2)

    def run(name: str, act) -> None:
        barrier.wait()
        try:
            act()
            outcome[name] = True
        except StoreRefused:
            outcome[name] = False

    withdraw = threading.Thread(
        target=run,
        args=("withdraw", lambda: RequestStore(root, "alice").withdraw("alice", request_id, TOOL)),
    )
    accept = threading.Thread(
        target=run,
        args=(
            "accept",
            lambda: RequestStore(root, "carol", admin=True).transition(
                Side.DECISION, request_id, TOOL, SENT, ACCEPTED, "carol"
            ),
        ),
    )
    for thread in (withdraw, accept):
        thread.start()
    for thread in (withdraw, accept):
        thread.join()
    return outcome


# ---------------------------------------------------------------------------
# Withdraw and clear


class TestWithdraw:
    def test_withdraw_a_sent_line(self, alice):
        sent = _send_two(alice)
        withdrawn = alice.withdraw("alice", sent.id, TOOL)
        assert withdrawn.state is RequesterState.WITHDRAWN
        assert alice.mine("alice")[0].state(TOOL) is RequesterState.WITHDRAWN

    def test_withdraw_for_another_login_is_refused(self, alice):
        sent = _send_two(alice)
        with pytest.raises(StoreRefused) as caught:
            alice.withdraw("bob", sent.id, TOOL)
        assert caught.value.code == "not_yours"
        assert alice.mine("alice")[0].state(TOOL) is SENT

    def test_withdraw_is_refused_once_decided(self, alice, admin):
        sent = _send_two(alice)
        admin.transition(Side.DECISION, sent.id, TOOL, SENT, ACCEPTED, "carol")
        with pytest.raises(StoreRefused) as caught:
            alice.withdraw("alice", sent.id, TOOL)
        assert caught.value.code == "decided"

    def test_withdraw_racing_an_accept_is_never_both_effective(self, tmp_path):
        for attempt in range(10):
            root = tmp_path / f"r{attempt}"
            alice = RequestStore(root, "alice")
            sent = _send_two(alice)
            outcome = _race_withdraw_and_accept(root, sent.id)
            assert outcome["withdraw"] != outcome["accept"], outcome
            state = alice.mine("alice")[0].state(TOOL)
            assert state is (RequesterState.WITHDRAWN if outcome["withdraw"] else ACCEPTED)

    def test_a_late_decision_on_a_withdrawn_line_is_void(self, alice, admin, tmp_path):
        sent = _send_two(alice)
        decision = Decision(sent.id, TOOL, ACCEPTED, "carol", line_hash(sent.line(TOOL)))
        alice.withdraw("alice", sent.id, TOOL)
        (tmp_path / DECISIONS_DIR / "alice").mkdir(parents=True, exist_ok=True)
        admin._write_decisions("alice", sent.id, {TOOL: decision})
        filed = alice.mine("alice")[0]
        assert filed.state(TOOL) is RequesterState.WITHDRAWN
        assert filed.decision(TOOL) is None

    def test_accepted_sibling_survives_a_withdraw_and_clear_finished(self, alice, admin):
        sent = _send_two(alice)
        admin.transition(Side.DECISION, sent.id, OTHER, SENT, ACCEPTED, "carol")
        before = alice.mine("alice")[0].request.line(OTHER)
        alice.withdraw("alice", sent.id, TOOL)
        assert alice.clear_finished("alice") == 1
        (filed,) = alice.mine("alice")
        assert [line.id for line in filed.request.lines] == [OTHER]
        assert filed.request.line(OTHER) == before
        assert filed.state(OTHER) is ACCEPTED
        prep = admin.transition(
            Side.DECISION,
            sent.id,
            OTHER,
            ACCEPTED,
            DecisionState.PREPARING,
            "carol",
            branch="b",
            preparing_since="2026-12-08T00:00:00Z",
        )
        assert prep.state is DecisionState.PREPARING

    def test_clear_finished_removes_only_terminal_lines(self, alice, admin):
        sent = _send_two(alice)
        admin.transition(Side.DECISION, sent.id, TOOL, SENT, DecisionState.DECLINED, "carol")
        assert alice.clear_finished("alice") == 1
        assert alice.clear_finished("alice") == 0
        (filed,) = alice.mine("alice")
        assert filed.state(OTHER) is SENT

    def test_clear_finished_drops_a_request_with_nothing_left(self, alice):
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        sent = alice.send("alice")
        alice.withdraw("alice", sent.id, TOOL)
        alice.clear_finished("alice")
        assert alice.mine("alice") == ()


# ---------------------------------------------------------------------------
# An admin's own line


class TestSendAndAccept:
    def test_the_line_leaves_the_draft_sent_and_accepted(self, admin):
        admin.put_line("carol", _line(), by=DraftedBy.PERSON)
        admin.put_line("carol", _line(OTHER), by=DraftedBy.PERSON)
        sent, decision = admin.send_and_accept(
            "carol", TOOL, "carol", source_fact={"f": 1}, base_fact={"f": 1}
        )
        assert decision.state is ACCEPTED and decision.line_hash == line_hash(sent.line(TOOL))
        assert sent.line(TOOL).source_fact == {"f": 1}
        assert [line.id for line in admin.draft("carol").lines] == [OTHER]
        (filed,) = admin.mine("carol")
        assert filed.state(TOOL) is ACCEPTED

    def test_later_staging_never_voids_its_decision(self, admin):
        admin.put_line("carol", _line(), by=DraftedBy.PERSON)
        admin.send_and_accept("carol", TOOL, "carol")
        admin.put_line("carol", _line(new="never"), by=DraftedBy.ASSISTANT)
        admin.put_line("carol", _line(new="always"), by=DraftedBy.PERSON)
        admin.put_line("carol", _line(new="never"), by=DraftedBy.PERSON)
        admin.send("carol")
        accepted = [f for f in admin.mine("carol") if f.decision(TOOL) is not None]
        assert len(accepted) == 1 and accepted[0].state(TOOL) is ACCEPTED

    def test_a_changed_line_is_refused(self, admin):
        staged = admin.put_line("carol", _line(), by=DraftedBy.PERSON)
        seen = line_hash(staged)
        admin.put_line("carol", _line(new="never"), by=DraftedBy.ASSISTANT)
        with pytest.raises(StoreRefused) as caught:
            admin.send_and_accept("carol", TOOL, "carol", expected_hash=seen)
        assert caught.value.code == "conflict"
        assert admin.mine("carol") == ()

    def test_only_the_admins_own_tray(self, alice, admin):
        alice.put_line("alice", _line(), by=DraftedBy.PERSON)
        with pytest.raises(StoreRefused) as caught:
            admin.send_and_accept("alice", TOOL, "carol")
        assert caught.value.code == "not_yours"


# ---------------------------------------------------------------------------
# Where a tray exists, and who the admins are


class TestEnvironment:
    @pytest.mark.parametrize(
        ("root", "login", "available"),
        [
            pytest.param(".", "alice", True, id="login-and-root"),
            pytest.param(".", "", False, id="empty-login"),
            pytest.param(".", None, False, id="no-login"),
            pytest.param(None, "alice", False, id="no-root-variable"),
            pytest.param("missing", "alice", False, id="root-not-on-disk"),
        ],
    )
    def test_tray_available(self, tmp_path, root, login, available):
        env = {} if root is None else {STORE_ROOT_ENV: str(tmp_path / root)}
        assert tray_available(env, login) is available

    @pytest.mark.parametrize(
        ("raw", "admins"),
        [
            ("", set()),
            ("carol", {"carol"}),
            ("carol,dave", {"carol", "dave"}),
            (" a  b ", {"a", "b"}),
        ],
    )
    def test_admins_from(self, raw, admins):
        assert admins_from({ADMINS_ENV: raw}) == admins


# ---------------------------------------------------------------------------
# The deployment: provisioning, and the web-terminal compose render


def _render(users, admin_renders):
    import copy

    import yaml
    from tests.deployment.web_terminals.test_golden_render import EXAMPLE_CONFIG

    from osprey.deployment.web_terminals.render import render_web_terminals

    config = copy.deepcopy(EXAMPLE_CONFIG)
    terminals = config["modules"]["web_terminals"]
    terminals["renders"]["admin"] = {"kind": "tier", "project": "dls_controls-admin"}
    terminals["users"] = users
    document = yaml.safe_load(
        render_web_terminals(config, settings_admin_renders=admin_renders)["docker-compose.web.yml"]
    )
    return {
        name.removeprefix("web-"): service
        for name, service in document["services"].items()
        if name.startswith("web-") and name != "web-nginx"
    }


def _env(service) -> dict[str, str]:
    return dict(entry.split("=", 1) for entry in service["environment"])


def _store_binds(service) -> list[str]:
    return [v for v in service["volumes"] if "settings_changes" in v]


ROOT_IN = "/opt/osprey/settings_changes"
SRC = "./var/settings_changes"


class TestComposeRender:
    @pytest.mark.parametrize(
        ("users", "admins"),
        [
            (["alice", "bob"], ""),
            (["alice", {"name": "carol", "index": 1, "tier": "admin"}], "carol"),
            (
                [
                    {"name": "dave", "index": 0, "tier": "admin"},
                    "alice",
                    {"name": "carol", "index": 2, "tier": "admin"},
                ],
                "carol,dave",
            ),
        ],
        ids=["no-admin", "one-admin", "two-admins"],
    )
    def test_every_terminal_is_named_the_store_and_the_admins(self, users, admins):
        services = _render(users, {"admin"})
        assert services
        for service in services.values():
            env = _env(service)
            assert env[STORE_ROOT_ENV] == ROOT_IN
            assert env[ADMINS_ENV] == admins

    def test_an_admin_reads_every_request_and_writes_the_decisions(self):
        services = _render(["alice", {"name": "carol", "index": 1, "tier": "admin"}], {"admin"})
        assert _store_binds(services["carol"]) == [
            f"{SRC}/changes:{ROOT_IN}/changes:ro",
            f"{SRC}/changes/carol:{ROOT_IN}/changes/carol",
            f"{SRC}/decisions:{ROOT_IN}/decisions",
        ]

    def test_no_admin_renders_makes_nobody_an_admin(self):
        services = _render(["alice", {"name": "carol", "index": 1, "tier": "admin"}], None)
        assert _env(services["carol"])[ADMINS_ENV] == ""
        assert f"{SRC}/decisions:{ROOT_IN}/decisions" not in _store_binds(services["carol"])

    def test_the_admin_renders_are_read_off_the_rendered_config(self, monkeypatch, tmp_path):
        from osprey.deployment.web_terminals import artifacts

        monkeypatch.setattr(
            artifacts,
            "rendered_configs",
            lambda config, root, layer_root=None: {
                "admin": {"web": {"config_panel": {"enabled": True}}},
                "worded": {"web": {"config_panel": {"enabled": "true"}}},
                "off": {"web": {"config_panel": {"enabled": False}}},
                "silent": {"web": {}},
            },
        )
        assert artifacts.settings_admin_renders({}, tmp_path) == {"admin", "worded"}


class TestProvisioning:
    def test_root_sides_and_each_login_are_provisioned_with_locks(self, tmp_path):
        import stat

        from osprey.deployment.compose_generator import (
            ensure_settings_changes_dirs,
            settings_changes_relpath,
        )

        assert settings_changes_relpath() == "var/settings_changes"
        gid = ensure_settings_changes_dirs(tmp_path, ["alice", "../evil", "carol"])
        root = tmp_path / "var" / "settings_changes"
        assert gid == root.stat().st_gid
        for login in ("alice", "carol"):
            for side in (CHANGES_DIR, DECISIONS_DIR):
                directory = root / side / login
                mode = directory.stat().st_mode
                assert mode & stat.S_ISGID and mode & stat.S_IWGRP
                assert (directory / ".lock").is_file()
        assert sorted(p.name for p in (root / CHANGES_DIR).iterdir()) == ["alice", "carol"]

    def test_the_build_path_provisions_the_root(self, tmp_path):
        from osprey.deployment.compose_generator import _ensure_agent_data_structure

        _ensure_agent_data_structure({"project_root": str(tmp_path)})
        root = tmp_path / "var" / "settings_changes"
        assert (root / CHANGES_DIR).is_dir() and (root / DECISIONS_DIR).is_dir()

    def test_a_rebuild_and_redeploy_keep_the_store_and_its_mounts(self, tmp_path):
        from osprey.deployment.compose_generator import (
            _ensure_agent_data_structure,
            ensure_settings_changes_dirs,
        )

        _ensure_agent_data_structure({"project_root": str(tmp_path)})
        ensure_settings_changes_dirs(tmp_path, ["alice"])
        root = tmp_path / "var" / "settings_changes"
        store = RequestStore(root, "alice")
        store.put_line("alice", _line(), by=DraftedBy.PERSON)
        sent = store.send("alice")
        mounts = _store_binds(_render(["alice"], set())["alice"])
        assert mounts

        _ensure_agent_data_structure({"project_root": str(tmp_path)})
        ensure_settings_changes_dirs(tmp_path, ["alice"])

        assert RequestStore(root, "alice").mine("alice")[0].request == sent
        assert _store_binds(_render(["alice"], set())["alice"]) == mounts
        assert all(m.startswith(f"{SRC}/") for m in mounts)
