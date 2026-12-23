"""A change request to an instruction text, through the terminals' routes.

The walk deployment (the ``demo`` preset, built once per run) serves a regular
login ``alice`` and the admin ``carol`` over one request store, each behind
the deployment's real gate, with the change-proposals service and its fake
forge declared or not. A text change follows the same flow as a setting
change: the regular login stages and sends it, the admin accepts or declines
it, and an accepted change is prepared into the deployment's own copy of the
piece, which the next build places where the piece already sat.

What makes a text line its own: it carries no marks and is never taken by
accept all; it is served under its part's plain title or quoted opening
heading and its readers, never its piece name; a change to a safety piece
needs that heading typed at accept, quote marks or not; its
placeholders stay as the author wrote them in the file; and its base is the
piece's source, so a source that moved since the request (a deployment edit
or a changed OSPREY text) is caught at accept, while a piece changed again
after the first change landed is not.
"""

# ruff: noqa: F811
from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from osprey.agent_runner.build_artifacts.catalog import PIECE_PLACEHOLDERS
from osprey.cli.build_persistence import PIECES_RECORD_FILENAME
from osprey.cli.templates import claude_code
from osprey.cli.templates.claude_code import _FRONTMATTER, base_fact
from osprey.interfaces.web_terminal.routes import settings_changes as routes
from osprey.settings_changes.line_words import assistant_words, opening_heading, quoted
from osprey.settings_changes.model import DecisionState, RequesterState
from osprey.settings_changes.store import RequestStore
from osprey.settings_registry import registry
from tests.cli._lifecycle_build import invoke_build
from tests.fixtures.lifecycle_repo import EXEMPLAR_DIRNAME, build_exemplar_repo, preserved_environ
from tests.fixtures.settings_walk import ADMIN, LOGINS, REGULAR, Walk, _snapshot
from tests.fixtures.settings_walk.harness import WalkTerminals, open_walk
from tests.interfaces.web_terminal.settings_page.conftest import (  # noqa: F401
    walk,
    walk_no_service,
)

#: The suite's auth seam would hand every request the operator secret; the
#: walk's requests carry their own credentials instead.
pytestmark = [pytest.mark.slow, pytest.mark.no_auth_seam]

P = routes.PREFIX

#: OSPREY's own words no deployment holds a copy of: a change creates the copy.
UNCOPIED = "error-handling"
UNCOPIED_HANDLE = f"text:{UNCOPIED}"
#: The facility guidance ``osprey init`` copies into the deployment, placeholder and all.
COPIED = "facility"
COPIED_HANDLE = f"text:{COPIED}"
#: An always-on safety piece: a strict line.
SAFETY = "safety"
SAFETY_HANDLE = f"text:{SAFETY}"

#: Each piece's deployment copy, by repository path.
UNCOPIED_FILE = f"agent/rules/{UNCOPIED}.md"
COPIED_FILE = f"agent/rules/{COPIED}.md"

#: The facility name the demo build fills into ``{facility_name}``.
FACILITY_NAME = "Example Research Facility"

#: What the walk's renders were copied from, inside a build directory.
_RENDER_DIRS = {REGULAR: "demo-readwrite", ADMIN: "demo-admin", "logbook": "demo-logbook"}


# ---------------------------------------------------------------------------
# The terminals and the flow


@pytest.fixture
def terminals(walk: Walk, tmp_path: Path) -> Iterator[WalkTerminals]:
    with open_walk(walk, tmp_path / "store") as opened:
        yield opened


@pytest.fixture
def terminals_no_service(walk_no_service: Walk, tmp_path: Path) -> Iterator[WalkTerminals]:
    with open_walk(walk_no_service, tmp_path / "store") as opened:
        yield opened


@pytest.fixture(params=["service", "no service"])
def either(
    request: pytest.FixtureRequest, walk: Walk, walk_no_service: Walk, tmp_path: Path
) -> Iterator[WalkTerminals]:
    """The terminals with the change-proposals service declared, and without."""
    chosen = walk if request.param == "service" else walk_no_service
    with open_walk(chosen, tmp_path / "store") as opened:
        yield opened


def _current(terminals: WalkTerminals, login: str, handle: str) -> str:
    """The text ``login``'s row offers to change: the piece's source."""
    answer = terminals.person(login, "GET", f"{P}/draftable")
    assert answer.status_code == 200, answer.text
    rows = {row["handle"]: row for row in answer.json()["rows"]}
    assert rows[handle]["type"] == "text", rows[handle]
    return rows[handle]["current"]


def _stage(terminals: WalkTerminals, login: str, handle: str, new: str) -> dict[str, Any]:
    answer = terminals.person(login, "POST", f"{P}/draft-line", json={"handle": handle, "new": new})
    assert answer.status_code == 200, answer.text
    return answer.json()


def _send(terminals: WalkTerminals, login: str = REGULAR) -> str:
    answer = terminals.person(login, "POST", f"{P}/send")
    assert answer.status_code == 200, answer.text
    return answer.json()["request"]["id"]


def _edited(terminals: WalkTerminals, handle: str, added: str, login: str = REGULAR) -> str:
    """``handle``'s current text with ``added`` as a paragraph at its end."""
    return _current(terminals, login, handle).rstrip("\n") + "\n\n" + added + "\n"


def _request(terminals: WalkTerminals, handle: str, added: str) -> tuple[str, str]:
    """The regular login sends one text change; its request id and new text."""
    new = _edited(terminals, handle, added)
    _stage(terminals, REGULAR, handle, new)
    return _send(terminals), new


def _accept(terminals: WalkTerminals, request_id: str, line_id: str, **extra: Any):
    return terminals.person(
        ADMIN,
        "POST",
        f"{P}/admin/accept",
        json={"request_id": request_id, "line_id": line_id, **extra},
    )


def _prepare(terminals: WalkTerminals, *refs: tuple[str, str]) -> httpx.Response:
    lines = [{"request_id": request_id, "line_id": line_id} for request_id, line_id in refs]
    return terminals.person(ADMIN, "POST", f"{P}/admin/prepare", json={"lines": lines})


def _incoming(terminals: WalkTerminals) -> dict[str, dict[str, Any]]:
    """Every incoming line, by line id."""
    answer = terminals.person(ADMIN, "GET", f"{P}/admin/incoming")
    assert answer.status_code == 200, answer.text
    return {line["id"]: line for item in answer.json()["requests"] for line in item["lines"]}


def _state(terminals: WalkTerminals, request_id: str, line_id: str) -> Any:
    store = RequestStore(terminals.store_root, ADMIN, admin=True)
    entry = next(entry for entry in store.incoming() if entry.request.id == request_id)
    return entry.state(line_id)


def _body(text: str) -> str:
    """A piece file's text without its frontmatter."""
    return _FRONTMATTER.sub("", text, count=1)


def _frontmatter(text: str) -> str:
    match = _FRONTMATTER.match(text)
    assert match is not None, text[:200]
    return match.group(0)


def _record(render: Path) -> dict[str, dict[str, Any]]:
    """The render's pieces record, by piece name."""
    record = json.loads((render / PIECES_RECORD_FILENAME).read_text(encoding="utf-8"))
    return {row["name"]: row for row in record["pieces"]}


def _copied_walk(walk: Walk, root: Path) -> Walk:
    """A copy of ``walk`` whose renders a test may change."""
    renders = {
        login: Path(shutil.copytree(walk.render(login), root / "renders" / login, symlinks=True))
        for login in LOGINS
    }
    return Walk(root=root, service=walk.service, renders=renders, repository=dict(walk.repository))


def _move_source(render: Path, name: str, added: str) -> None:
    """Rewrite ``render``'s recorded source of ``name``, as a rebuild after an edit would."""
    path = render / PIECES_RECORD_FILENAME
    record = json.loads(path.read_text(encoding="utf-8"))
    row = next(row for row in record["pieces"] if row["name"] == name)
    row["source"] = row["source"].rstrip("\n") + "\n\n" + added + "\n"
    row["source_hash"] = base_fact(row["source"])
    path.write_text(json.dumps(record), encoding="utf-8")


# ---------------------------------------------------------------------------
# The regular login drafts and sends


class TestDraftAndSend:
    def test_a_text_change_is_staged_with_its_diff_and_no_marks(self, terminals):
        new = _edited(terminals, UNCOPIED_HANDLE, "Report the error once, in one sentence.")

        line = _stage(terminals, REGULAR, UNCOPIED_HANDLE, new)["line"]

        assert line["handle"] == UNCOPIED_HANDLE
        assert line["marks"] == []
        assert line["old"] is None and line["new"] is None
        assert line["diff"]["added"] >= 1 and line["diff"]["removed"] == 0
        added = [row for row in line["diff"]["lines"] if row["kind"] == "added"]
        assert any("Report the error once" in json.dumps(row) for row in added)

    def test_staging_the_text_it_already_has_leaves_nothing_in_the_tray(self, terminals):
        current = _current(terminals, REGULAR, UNCOPIED_HANDLE)

        staged = _stage(terminals, REGULAR, UNCOPIED_HANDLE, current)

        assert staged["line"] is None
        tray = terminals.person(REGULAR, "GET", f"{P}/draft").json()
        assert tray["lines"] == []

    def test_a_sent_text_change_reaches_the_admin_as_a_text_line(self, terminals):
        request_id, _ = _request(terminals, UNCOPIED_HANDLE, "Name the tool that failed.")

        mine = terminals.person(REGULAR, "GET", f"{P}/mine").json()["requests"]
        assert [item["id"] for item in mine] == [request_id]
        assert mine[0]["lines"][0]["state"] == RequesterState.SENT.value
        line = _incoming(terminals)[UNCOPIED_HANDLE]
        assert line["typed_name"] is None
        assert line["accept_all_skips"] is True
        assert line["refusal"] is None
        assert line["diff"]["added"] >= 1

    def test_the_request_records_the_pieces_source_as_its_base(self, terminals):
        current = _current(terminals, REGULAR, UNCOPIED_HANDLE)
        request_id, _ = _request(terminals, UNCOPIED_HANDLE, "Name the tool that failed.")

        store = RequestStore(terminals.store_root, ADMIN, admin=True)
        entry = next(entry for entry in store.incoming() if entry.request.id == request_id)
        assert entry.request.line(UNCOPIED_HANDLE).source_fact == {"text": base_fact(current)}


# ---------------------------------------------------------------------------
# The admin accepts, prepares, and the next build renders it


@dataclass(frozen=True)
class Landed:
    """One pull request of two accepted text changes, built into a fresh deployment."""

    walk: Walk
    files: dict[str, str]
    description: str
    added: list[str]
    new: dict[str, str]
    rebuilt: Walk


#: The paragraphs the landed changes add.
UNCOPIED_WORDS = "Quote the error message exactly as the tool returned it."
COPIED_WORDS = "At {facility_name}, the control room is staffed around the clock."


@pytest.fixture(scope="module")
def landed(walk: Walk, tmp_path_factory: pytest.TempPathFactory) -> Landed:
    """The regular login's two text changes accepted, prepared and built.

    The prepared files are written into the exemplar of the ``demo`` preset,
    given the walk's project name, facility name and service, and built; its
    renders and its repository are the deployment after the pull request merged.
    """
    root = tmp_path_factory.mktemp("text-landed")
    with open_walk(walk, root / "store") as terminals:
        new = {
            UNCOPIED_HANDLE: _edited(terminals, UNCOPIED_HANDLE, UNCOPIED_WORDS),
            COPIED_HANDLE: _edited(terminals, COPIED_HANDLE, COPIED_WORDS),
        }
        for handle, text in new.items():
            _stage(terminals, REGULAR, handle, text)
        request_id = _send(terminals)
        for handle in new:
            answer = _accept(terminals, request_id, handle)
            assert answer.status_code == 200, answer.text
            assert answer.json()["marks"] == []
        prepared = _prepare(terminals, *((request_id, handle) for handle in new))
        assert prepared.status_code == 200, prepared.text
        assert terminals.forge is not None
        [commit] = terminals.forge.commits_created
        [opened] = terminals.forge.requests_created
        for handle in new:
            assert _state(terminals, request_id, handle) is DecisionState.IN_PULL_REQUEST

    with preserved_environ():
        repo = build_exemplar_repo(root / "repo" / "demo")
        profile = repo / "profile.yml"
        text = profile.read_text(encoding="utf-8")
        named = f"\nproject_name: {EXEMPLAR_DIRNAME}\n"
        assert text.count(named) == 1
        profile.write_text(
            text.replace(named, "\nproject_name: demo\n") + "\nchange_proposals: {}\n",
            encoding="utf-8",
        )
        identity = "facility/identity.yaml"
        for path, text in {identity: walk.repository[identity], **commit["files"]}.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(text, encoding="utf-8")
        result = invoke_build(repo)
    assert result.exit_code == 0, result.output
    rebuilt = Walk(
        root=root,
        service=True,
        renders={login: repo / "build" / name for login, name in _RENDER_DIRS.items()},
        repository=_snapshot(repo),
    )
    return Landed(
        walk=walk,
        files=commit["files"],
        description=opened["description"],
        added=commit["added"],
        new=new,
        rebuilt=rebuilt,
    )


class TestAcceptAndPrepare:
    def test_an_uncopied_piece_gets_its_first_deployment_copy(self, landed):
        assert UNCOPIED_FILE in landed.added
        written = landed.files[UNCOPIED_FILE]
        assert _body(written) == landed.new[UNCOPIED_HANDLE]
        record = _record(landed.walk.render(REGULAR))
        assert _frontmatter(written) == f"---\nbased_on: {record[UNCOPIED]['source_hash']}\n---\n\n"

    def test_an_edit_keeps_the_placeholders_in_the_target_file(self, landed):
        written = landed.files[COPIED_FILE]

        assert COPIED_FILE not in landed.added
        assert _body(written) == landed.new[COPIED_HANDLE]
        assert "{facility_name}" in COPIED_WORDS and COPIED_WORDS in written
        assert FACILITY_NAME not in written
        before = landed.walk.repository[COPIED_FILE]
        assert _frontmatter(written) == _frontmatter(before)

    def test_the_pull_request_names_each_text_by_its_size_not_its_words(self, landed):
        record = _record(landed.walk.render(REGULAR))
        for name in (UNCOPIED, COPIED):
            label = quoted(opening_heading(record[name]["source"]))
            assert f"**{label}**: " in landed.description
        assert "text:" not in landed.description
        assert UNCOPIED_WORDS not in landed.description
        assert "control room is staffed" not in landed.description

    def test_the_next_build_renders_the_new_text_where_the_piece_sat(self, landed):
        before = _record(landed.walk.render(REGULAR))
        after = _record(landed.rebuilt.render(REGULAR))

        for name, handle in ((UNCOPIED, UNCOPIED_HANDLE), (COPIED, COPIED_HANDLE)):
            assert after[name]["source"] == landed.new[handle]
            assert after[name]["readers"] == before[name]["readers"]
            assert after[name]["drifted"] is False
        filled = COPIED_WORDS.replace("{facility_name}", FACILITY_NAME)
        assert filled in after[COPIED]["body"]
        claude_md = (landed.rebuilt.render(REGULAR) / "CLAUDE.md").read_text(encoding="utf-8")
        assert UNCOPIED_WORDS in claude_md
        assert filled in claude_md
        assert "based_on" not in claude_md
        assert not any("{" + name + "}" in claude_md for name in PIECE_PLACEHOLDERS)

    def test_the_rebuilt_row_offers_the_landed_text(self, landed, tmp_path):
        with open_walk(landed.rebuilt, tmp_path / "store") as terminals:
            assert _current(terminals, REGULAR, COPIED_HANDLE) == landed.new[COPIED_HANDLE]

    def test_accepting_without_the_service_records_the_renders_base(self, terminals_no_service):
        terminals = terminals_no_service
        current = _current(terminals, ADMIN, UNCOPIED_HANDLE)
        request_id, _ = _request(terminals, UNCOPIED_HANDLE, "Name the tool that failed.")

        answer = _accept(terminals, request_id, UNCOPIED_HANDLE)

        assert answer.status_code == 200, answer.text
        assert answer.json()["base_fact"] == {"text": base_fact(current)}
        assert _state(terminals, request_id, UNCOPIED_HANDLE) is DecisionState.ACCEPTED


# ---------------------------------------------------------------------------
# Decline


class TestDecline:
    def test_a_declined_text_change_changes_nothing(self, terminals):
        render = terminals.walk.render(REGULAR)
        record_before = (render / PIECES_RECORD_FILENAME).read_bytes()
        request_id, _ = _request(terminals, COPIED_HANDLE, "A paragraph nobody wanted.")

        answer = terminals.person(
            ADMIN,
            "POST",
            f"{P}/admin/decline",
            json={"request_id": request_id, "line_id": COPIED_HANDLE, "reason": "not now"},
        )

        assert answer.status_code == 200, answer.text
        assert _state(terminals, request_id, COPIED_HANDLE) is DecisionState.DECLINED
        assert (render / PIECES_RECORD_FILENAME).read_bytes() == record_before
        assert terminals.forge.commits_created == []
        assert terminals.forge.requests_created == []
        mine = terminals.person(REGULAR, "GET", f"{P}/mine").json()["requests"]
        line = mine[0]["lines"][0]
        assert line["state"] == DecisionState.DECLINED.value
        assert line["decision_reason"] == "not now"


# ---------------------------------------------------------------------------
# Safety pieces are strict lines


def _heading(terminals: WalkTerminals, name: str, login: str = ADMIN) -> str:
    """The words of the heading ``name``'s text opens with, in ``login``'s render."""
    heading = opening_heading(_record(terminals.walk.render(login))[name]["source"])
    assert heading, name
    return heading


class TestSafetyPiece:
    def test_the_admin_sees_the_name_to_type(self, terminals):
        _request(terminals, SAFETY_HANDLE, "Ask the shift lead before any write.")

        line = _incoming(terminals)[SAFETY_HANDLE]

        heading = _heading(terminals, SAFETY)
        assert line["typed_name"] == heading
        assert line["label"] == quoted(heading)
        assert line["typed_name"] != SAFETY
        assert line["accept_all_skips"] is True

    def test_accept_needs_the_typed_name(self, either):
        request_id, _ = _request(either, SAFETY_HANDLE, "Ask the shift lead before any write.")

        refused = _accept(either, request_id, SAFETY_HANDLE)
        wrong = _accept(either, request_id, SAFETY_HANDLE, typed_name="error-handling")
        piece_name = _accept(either, request_id, SAFETY_HANDLE, typed_name=SAFETY)
        typed = _accept(
            either,
            request_id,
            SAFETY_HANDLE,
            typed_name=f"  {quoted(_heading(either, SAFETY)).lower()} ",
        )

        for answer in (refused, wrong, piece_name):
            assert answer.status_code == 409 and answer.json()["detail"] == routes._TYPE_NAME
        assert typed.status_code == 200, typed.text
        assert _state(either, request_id, SAFETY_HANDLE) is DecisionState.ACCEPTED

    def test_accept_all_skips_every_text_line(self, terminals):
        _stage(
            terminals,
            REGULAR,
            SAFETY_HANDLE,
            _edited(terminals, SAFETY_HANDLE, "Ask the shift lead."),
        )
        _stage(
            terminals,
            REGULAR,
            UNCOPIED_HANDLE,
            _edited(terminals, UNCOPIED_HANDLE, "Name the tool."),
        )
        request_id = _send(terminals)

        answer = terminals.person(ADMIN, "POST", f"{P}/admin/accept-all")

        assert answer.status_code == 200, answer.text
        assert answer.json()["accepted"] == []
        skipped = {item["line_id"] for item in answer.json()["skipped"]}
        assert skipped == {SAFETY_HANDLE, UNCOPIED_HANDLE}
        for handle in skipped:
            assert _state(terminals, request_id, handle) is RequesterState.SENT
        assert terminals.forge.commits_created == []


# ---------------------------------------------------------------------------
# A text line is served under its words, never its piece name


class TestLineWords:
    def test_every_place_a_text_line_is_served_names_it_by_its_words(self, terminals):
        heading = quoted(_heading(terminals, UNCOPIED, REGULAR))
        rows = {
            row["handle"]: row
            for row in terminals.person(REGULAR, "GET", f"{P}/draftable").json()["rows"]
        }
        staged = _stage(
            terminals, REGULAR, UNCOPIED_HANDLE, _edited(terminals, UNCOPIED_HANDLE, "Once.")
        )["line"]
        tray = terminals.person(REGULAR, "GET", f"{P}/draft").json()["lines"]
        request_id = _send(terminals)
        mine = terminals.person(REGULAR, "GET", f"{P}/mine").json()["requests"][0]["lines"]
        incoming = _incoming(terminals)[UNCOPIED_HANDLE]

        served = [rows[UNCOPIED_HANDLE], staged, tray[0], mine[0], incoming]
        copy = assistant_words()
        readers = [
            {"name": None, "audience": copy["audience"]["everyone"], "read": copy["read"]["always"]}
        ]
        for view in served:
            assert view["label"] == heading, view
            assert view["readers"] == readers, view
            assert view["section"] == "assistant"
            assert view["reach"] == registry().change_copy["tray"]["every_login"]
        assert incoming["typed_name"] is None
        assert request_id


# ---------------------------------------------------------------------------
# A moved source is caught at accept


class TestMovedSource:
    def test_a_deployment_edit_at_the_forge_is_caught_and_confirmed(self, terminals):
        request_id, _ = _request(terminals, COPIED_HANDLE, "The requested paragraph.")
        assert terminals.forge is not None
        edited = terminals.walk.repository[COPIED_FILE] + "\nA paragraph merged meanwhile.\n"
        terminals.forge.contents[COPIED_FILE] = edited.encode("utf-8")

        moved = _accept(terminals, request_id, COPIED_HANDLE)

        assert moved.status_code == 409, moved.text
        assert moved.json()["detail"] == routes._MOVED
        assert moved.json()["moved"] is True
        assert moved.json()["base_fact"] == {"text": base_fact(edited)}
        assert _state(terminals, request_id, COPIED_HANDLE) is RequesterState.SENT
        confirmed = _accept(
            terminals, request_id, COPIED_HANDLE, base_fact=moved.json()["base_fact"]
        )
        assert confirmed.status_code == 200, confirmed.text
        assert _state(terminals, request_id, COPIED_HANDLE) is DecisionState.ACCEPTED

    def test_a_changed_osprey_text_is_caught_for_an_uncopied_piece(self, terminals, monkeypatch):
        request_id, _ = _request(terminals, UNCOPIED_HANDLE, "The requested paragraph.")
        changed = base_fact("OSPREY's error protocol, reworded in a later release.\n")
        monkeypatch.setattr(claude_code, "bundled_base_fact", lambda piece: changed)

        moved = _accept(terminals, request_id, UNCOPIED_HANDLE)

        assert moved.status_code == 409, moved.text
        assert moved.json()["detail"] == routes._MOVED
        assert moved.json()["base_fact"] == {"text": changed}
        assert _state(terminals, request_id, UNCOPIED_HANDLE) is RequesterState.SENT

    def test_a_deployment_edit_is_caught_by_the_admins_render_without_the_service(
        self, walk_no_service, tmp_path
    ):
        copied = _copied_walk(walk_no_service, tmp_path / "walk")
        with open_walk(copied, tmp_path / "store") as terminals:
            request_id, _ = _request(terminals, COPIED_HANDLE, "The requested paragraph.")
            _move_source(copied.render(ADMIN), COPIED, "A paragraph merged meanwhile.")
            moved_to = _current(terminals, ADMIN, COPIED_HANDLE)

            moved = _accept(terminals, request_id, COPIED_HANDLE)

            assert moved.status_code == 409, moved.text
            assert moved.json()["detail"] == routes._MOVED
            assert moved.json()["base_fact"] == {"text": base_fact(moved_to)}
            confirmed = _accept(
                terminals, request_id, COPIED_HANDLE, base_fact=moved.json()["base_fact"]
            )
            assert confirmed.status_code == 200, confirmed.text

    def test_a_moved_source_is_caught_again_at_prepare(self, terminals):
        request_id, _ = _request(terminals, COPIED_HANDLE, "The requested paragraph.")
        accepted = _accept(terminals, request_id, COPIED_HANDLE)
        assert accepted.status_code == 200, accepted.text
        assert terminals.forge is not None
        edited = terminals.walk.repository[COPIED_FILE] + "\nA paragraph merged meanwhile.\n"
        terminals.forge.contents[COPIED_FILE] = edited.encode("utf-8")

        prepared = _prepare(terminals, (request_id, COPIED_HANDLE))

        assert prepared.status_code == 409, prepared.text
        assert prepared.json()["detail"] == routes._PREPARE_MOVED
        assert terminals.forge.commits_created == []
        assert _state(terminals, request_id, COPIED_HANDLE) is RequesterState.SENT


# ---------------------------------------------------------------------------
# The same piece changed twice in a row


class TestChangedTwice:
    def test_a_second_edit_in_the_tray_keeps_the_first_base(self, terminals):
        first = _edited(terminals, COPIED_HANDLE, "A first paragraph.")
        _stage(terminals, REGULAR, COPIED_HANDLE, first)
        second = first + "\nA second paragraph.\n"
        line = _stage(terminals, REGULAR, COPIED_HANDLE, second)["line"]
        assert line["diff"]["removed"] == 0
        request_id = _send(terminals)

        accepted = _accept(terminals, request_id, COPIED_HANDLE)

        assert accepted.status_code == 200, accepted.text
        prepared = _prepare(terminals, (request_id, COPIED_HANDLE))
        assert prepared.status_code == 200, prepared.text
        assert terminals.forge is not None
        assert _body(terminals.forge.commits_created[0]["files"][COPIED_FILE]) == second

    def test_a_piece_changed_again_after_its_first_change_landed_is_not_moved(
        self, landed, tmp_path
    ):
        with open_walk(landed.rebuilt, tmp_path / "store") as terminals:
            request_id, new = _request(terminals, UNCOPIED_HANDLE, "And say what was tried.")

            accepted = _accept(terminals, request_id, UNCOPIED_HANDLE)

            assert accepted.status_code == 200, accepted.text
            assert accepted.json()["base_fact"] == {"text": base_fact(landed.new[UNCOPIED_HANDLE])}
            prepared = _prepare(terminals, (request_id, UNCOPIED_HANDLE))
            assert prepared.status_code == 200, prepared.text
            assert terminals.forge is not None
            written = terminals.forge.commits_created[0]["files"][UNCOPIED_FILE]
            assert _body(written) == new
            assert _frontmatter(written) == _frontmatter(landed.files[UNCOPIED_FILE])


# ---------------------------------------------------------------------------
# The admin's own change


class TestAdminsOwnChange:
    def test_an_admins_own_text_change_goes_straight_to_accepted(self, either):
        _stage(either, ADMIN, UNCOPIED_HANDLE, _edited(either, UNCOPIED_HANDLE, "Be brief.", ADMIN))

        answer = either.person(
            ADMIN, "POST", f"{P}/admin/send-and-accept", json={"line_id": UNCOPIED_HANDLE}
        )

        assert answer.status_code == 200, answer.text
        assert answer.json()["accepted"] == UNCOPIED_HANDLE
        request_id = answer.json()["request"]["id"]
        assert _state(either, request_id, UNCOPIED_HANDLE) is DecisionState.ACCEPTED
        assert either.person(ADMIN, "GET", f"{P}/draft").json()["lines"] == []

    def test_an_admins_own_safety_change_needs_the_typed_name(self, either):
        _stage(either, ADMIN, SAFETY_HANDLE, _edited(either, SAFETY_HANDLE, "Ask first.", ADMIN))

        refused = either.person(
            ADMIN, "POST", f"{P}/admin/send-and-accept", json={"line_id": SAFETY_HANDLE}
        )
        piece_name = either.person(
            ADMIN,
            "POST",
            f"{P}/admin/send-and-accept",
            json={"line_id": SAFETY_HANDLE, "typed_name": SAFETY},
        )
        typed = either.person(
            ADMIN,
            "POST",
            f"{P}/admin/send-and-accept",
            json={"line_id": SAFETY_HANDLE, "typed_name": _heading(either, SAFETY)},
        )

        for answer in (refused, piece_name):
            assert answer.status_code == 409 and answer.json()["detail"] == routes._TYPE_NAME
        assert typed.status_code == 200, typed.text
        request_id = typed.json()["request"]["id"]
        assert _state(either, request_id, SAFETY_HANDLE) is DecisionState.ACCEPTED
