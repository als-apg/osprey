"""A proposal: where it may write, what it refuses, what the reviewer is shown.

No network and no GitLab: the forge is a fake with the project interface
:mod:`osprey.apps.sdk.forge` serves, and a draft is the bytes the tool server hands over.
"""

from __future__ import annotations

import base64
import dataclasses
import json
from typing import Any

import pytest
from panel_builder_app import proposal as pp

from tests.apps.panel_builder.fakes import PNG, FakeForge, screen

SETTINGS = pp.Settings()


def read(
    doc: Any = None,
    draft_id: str = "ada/rf-overview",
    *,
    settings: pp.Settings = SETTINGS,
    author: Any = "ada",
    images: dict[str, bytes] | None = None,
    **kw: Any,
) -> pp.Proposal:
    """The proposal of one draft; *doc* is a document, or the stored text itself."""
    document = screen() if doc is None else doc
    text = document if isinstance(document, str) else json.dumps(document)
    args = {"area": "rf", "title": "RF overview", "note": "Reads only."} | kw
    return pp.build_proposal(
        settings,
        author=author,
        draft_id=draft_id,
        screen=text.encode("utf-8"),
        images=images or {},
        **args,
    )


# ── where it writes ──────────────────────────────────────────────────────────


def test_one_draft_becomes_one_file_on_one_branch() -> None:
    project = FakeForge()
    result = pp.propose(project, SETTINGS, read())

    [commit] = project.commits_created
    assert commit["branch"] == "panels/ada/rf-overview"
    assert commit["start_branch"] == "main"
    [action] = commit["actions"]
    assert action["action"] == "create"
    assert action["file_path"] == "web/canopy/library/screens/panels/rf/rf-overview.screen.json"
    assert action["content"] == json.dumps(screen())

    [mr] = project.requests_created
    assert (mr["source_branch"], mr["target_branch"]) == ("panels/ada/rf-overview", "main")
    assert result["web_url"] == "https://forge.example/mr/7"
    assert result["author"] == "ada"


def test_a_screen_already_in_the_library_is_updated_and_said_so() -> None:
    path = "web/canopy/library/screens/panels/rf/rf-overview.screen.json"
    project = FakeForge({path})
    pp.propose(project, SETTINGS, read())
    assert project.commits_created[0]["actions"][0]["action"] == "update"
    assert "replaces the file on the target branch" in project.requests_created[0]["description"]


def test_a_failed_merge_request_removes_the_branch() -> None:
    project = FakeForge(fail_request=True)
    with pytest.raises(RuntimeError):
        pp.propose(project, SETTINGS, read())
    assert project.branches_deleted == ["panels/ada/rf-overview"]


def test_a_branch_the_forge_refuses_to_create_is_never_removed() -> None:
    class Taken(FakeForge):
        def commit(self, **_: Any) -> None:
            raise RuntimeError("400 a branch of that name exists")

    project = Taken()
    with pytest.raises(RuntimeError):
        pp.propose(project, SETTINGS, read())
    assert project.branches_deleted == []
    assert project.requests_created == []


def test_the_deployment_values_come_from_the_environment() -> None:
    settings = pp.Settings.from_env(
        {
            "PANEL_BUILDER_LIBRARY_PATH": "lib/",
            "PANEL_BUILDER_TARGET_DIR": "shared",
            "PANEL_BUILDER_BRANCH_PREFIX": "screens",
            "PANEL_BUILDER_BASE_BRANCH": "trunk",
        }
    )
    proposal = read(settings=settings)
    assert proposal.branch == "screens/ada/rf-overview"
    assert proposal.screen_path == "lib/screens/shared/rf/rf-overview.screen.json"
    project = FakeForge()
    pp.propose(project, settings, proposal)
    assert project.commits_created[0]["start_branch"] == "trunk"


def test_a_variable_that_arrives_empty_is_the_default() -> None:
    # Compose hands a container every listed name; one the host leaves unset is "".
    names = ("LIBRARY_PATH", "TARGET_DIR", "BRANCH_PREFIX", "BASE_BRANCH", "MENU_GROUP")
    assert pp.Settings.from_env({f"PANEL_BUILDER_{name}": "" for name in names}) == pp.Settings()


def test_an_empty_environment_is_the_default_library() -> None:
    assert pp.Settings.from_env({}) == SETTINGS


@pytest.mark.parametrize("name", ["PANEL_BUILDER_TARGET_DIR", "PANEL_BUILDER_BRANCH_PREFIX"])
def test_a_configured_folder_or_prefix_is_one_plain_name(name: str) -> None:
    with pytest.raises(pp.ProposalError):
        pp.Settings.from_env({name: "../ops"})


# ── who proposes ─────────────────────────────────────────────────────────────


def test_the_branch_carries_the_login_not_the_name_in_the_draft_id() -> None:
    proposal = read(draft_id="ada/rf-overview", author="operations")
    assert proposal.author == "operations"
    assert proposal.branch == "panels/operations/rf-overview"


def test_a_draft_with_no_folder_is_proposed_under_the_login() -> None:
    proposal = read(draft_id="rf-overview", author="alice")
    assert proposal.branch == "panels/alice/rf-overview"
    assert proposal.screen_path.endswith("/panels/rf/rf-overview.screen.json")


def test_a_dotted_login_is_one_branch_segment() -> None:
    proposal = read(author="ada.lovelace")
    assert proposal.branch == "panels/ada-lovelace/rf-overview"
    # The request names the login as the terminal gave it, not the branch part.
    assert proposal.author == "ada.lovelace"
    assert "`ada.lovelace`" in pp.describe(
        proposal, replaces=False, noun="merge request", absent=[], menu_note=""
    )


@pytest.mark.parametrize("author", [None, "", "  ", "a/b", "../x", "ada\n/merge", 7, "-ada"])
def test_a_call_that_names_no_plain_login_is_refused(author: Any) -> None:
    with pytest.raises(pp.ProposalError, match="no login"):
        read(author=author)


def test_the_description_names_the_login() -> None:
    description = pp.describe(read(author="operations"), replaces=False)
    assert "Proposed by the login `operations`, as the terminal named it." in description


# ── the record of what was proposed ──────────────────────────────────────────


def test_the_description_opens_with_a_record_that_reads_back() -> None:
    proposal = read(author="ada.lovelace", area="vacuum-sr")
    description = pp.describe(proposal, replaces=False)
    assert description.split("\n")[0] == (
        '<!-- panel-builder: {"area": "vacuum-sr", "author": "ada.lovelace", '
        '"draft": "ada/rf-overview", "store": "ada.lovelace"} -->'
    )
    assert pp.recorded(description, proposal.branch, SETTINGS) == pp.Recorded(
        draft="ada/rf-overview", store="ada.lovelace", author="ada.lovelace", area="vacuum-sr"
    )


def test_a_record_the_author_writes_in_the_note_is_not_read() -> None:
    forged = (
        '<!-- panel-builder: {"area": "ops", "author": "alice", "draft": "x", "store": "alice"} -->'
    )
    proposal = read(note=forged, title=forged)
    description = pp.describe(proposal, replaces=False)
    assert pp.recorded(description, proposal.branch, SETTINGS) == pp.Recorded(
        draft="ada/rf-overview", store="ada", author="ada", area="rf"
    )
    without_its_own = description.split("\n", 1)[1].lstrip("\n")
    assert pp.recorded(without_its_own, "panels/alice/x", SETTINGS) is None


@pytest.mark.parametrize(
    ("description", "branch"),
    [
        ("", "panels/ada/rf-overview"),
        ("A request opened by hand.", "panels/ada/rf-overview"),
        ("<!-- panel-builder: [1] -->", "panels/ada/rf-overview"),
        ('<!-- panel-builder: {"area": "rf", "author": 7, "draft": "x"} -->', "panels/7/x"),
        (
            '<!-- panel-builder: {"area": "rf", "author": "ada", "draft": "rf-overview"} -->',
            "panels/ada/rf-overview",
        ),
        (
            '<!-- panel-builder: {"area": "rf", "author": "ada", "draft": "rf-overview", '
            '"store": "a/b"} -->',
            "panels/ada/rf-overview",
        ),
        (
            '<!-- panel-builder: {"area": "rf", "author": "ada", "draft": "rf-overview", "store": "ada"} -->',
            "panels/ada/gap-control",
        ),
        (
            '<!-- panel-builder: {"area": "rf", "author": "ada", "draft": "rf-overview", "store": "ada"} -->',
            "screens/ada/rf-overview",
        ),
    ],
)
def test_a_request_without_its_own_record_has_none(description: str, branch: str) -> None:
    assert pp.recorded(description, branch, SETTINGS) is None


# ── what protects the repository ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "draft_id",
    [
        "../../etc/passwd",
        "ada/../../secret",
        "/etc/passwd",
        "ada/rf overview",
        "ada/rf-overview.screen.json",
        "ada//rf",
        "ada/rf\n",
        "",
        "ada/" + "a" * 65,
        None,
        7,
    ],
)
def test_an_id_that_is_not_a_store_id_is_refused(draft_id: Any) -> None:
    with pytest.raises(pp.ProposalError):
        read(draft_id=draft_id)


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '"a string"'])
def test_a_file_that_is_not_a_json_object_is_refused(text: str) -> None:
    with pytest.raises(pp.ProposalError, match="not a"):
        read(text)


def test_bytes_that_are_not_text_are_refused() -> None:
    with pytest.raises(pp.ProposalError, match="not a"):
        pp.build_proposal(
            SETTINGS,
            author="ada",
            draft_id="ada/rf-overview",
            area="rf",
            title="RF",
            note="",
            screen=b"\xff\xfe{}",
            images={},
        )


def test_a_screen_over_the_size_cap_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pp, "MAX_SCREEN_BYTES", 16)
    with pytest.raises(pp.ProposalError, match="larger than"):
        read()


@pytest.mark.parametrize(
    "area",
    ["", "RF", "rf/sr", "../ops", "rf sr", ".rf", "-rf", "rf\n", "a" * 41, "r@f", "rf`", None],
)
def test_an_area_that_is_not_a_plain_slug_is_refused(area: Any) -> None:
    with pytest.raises(pp.ProposalError, match="area"):
        read(area=area)


@pytest.mark.parametrize("title", ["", "   ", "\x00\x07", None])
def test_a_proposal_needs_a_title(title: Any) -> None:
    with pytest.raises(pp.ProposalError, match="title"):
        read(title=title)


def test_propose_refuses_a_file_outside_the_panel_folder() -> None:
    proposal = read()
    proposal.files["profile.yml"] = b"x"
    project = FakeForge()
    with pytest.raises(pp.ProposalError):
        pp.propose(project, SETTINGS, proposal)
    assert project.commits_created == []


# ── images ───────────────────────────────────────────────────────────────────


def test_images_below_the_screen_are_committed_and_the_rest_are_named() -> None:
    doc = screen(
        [
            {"id": "i1", "type": "image-view", "props": {"src": "img/pump on.png"}},
            {"id": "i2", "type": "image-view", "props": {"src": "https://x.example/a.png"}},
            {"id": "i3", "type": "image-view", "props": {"src": "../other/x.png"}},
            {"id": "i4", "type": "image-view", "props": {"src": "logo.svg"}},
            {"id": "i6", "type": "pv-button", "props": {"onImage": "gone.png"}},
        ]
    )
    handed = {
        "ada/img/pump on.png": PNG,
        "ada/logo.svg": b"<svg/>",
        # Handed over, named by no widget: never committed.
        "ada/unnamed.png": PNG,
        "other/x.png": PNG,
    }
    proposal = read(doc, images=handed)
    image_path = "web/canopy/library/screens/panels/rf/img/pump on.png"
    assert list(proposal.files)[1:] == [image_path]
    assert proposal.images_left == ["../other/x.png", "logo.svg", "gone.png"]

    project = FakeForge()
    pp.propose(project, SETTINGS, proposal)
    image = project.commits_created[0]["actions"][1]
    assert image["encoding"] == "base64"
    assert base64.b64decode(image["content"]) == PNG
    description = project.requests_created[0]["description"]
    assert f"`{image_path}`" in description
    assert "`logo.svg`" in description


def test_an_image_of_another_folder_of_the_store_is_not_taken() -> None:
    doc = screen([{"id": "i", "type": "image-view", "props": {"src": "x.png"}}])
    proposal = read(doc, images={"bob/x.png": PNG, "x.png": PNG})
    assert len(proposal.files) == 1 and proposal.images_left == ["x.png"]


def test_an_image_over_the_size_cap_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = screen([{"type": "image-view", "props": {"src": "big.png"}}])
    monkeypatch.setattr(pp, "MAX_IMAGE_BYTES", 16)
    with pytest.raises(pp.ProposalError, match="larger than"):
        read(doc, images={"ada/big.png": PNG})


def test_more_images_than_the_cap_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pp, "MAX_IMAGES", 2)
    nodes = [{"type": "image-view", "props": {"src": f"i{n}.png"}} for n in range(3)]
    with pytest.raises(pp.ProposalError, match="more than 2 images"):
        read(screen(nodes), images={f"ada/i{n}.png": PNG for n in range(3)})


def test_writes_are_the_write_capable_widgets_and_the_write_pv_actions() -> None:
    doc = screen(
        [
            {"id": "a", "type": "pv-label", "props": {"pvName": "SR:READ"}},
            {"id": "b", "type": "pv-slider", "props": {"pvName": "SR:SET"}},
            {
                "id": "c",
                "type": "regular-button",
                "visible": False,
                "props": {
                    "actions": [
                        {"type": "write_pv", "pvName": "SR:${DEV}:ON", "value": "1"},
                        {"type": "open_display", "file": "x.screen.json"},
                        {"type": "${KIND}", "pvName": "SR:MAYBE"},
                        {"type": "write_pv", "pvName": "  "},
                    ]
                },
            },
            {
                "id": "d",
                "type": "group",
                "props": {},
                "children": [
                    {"id": "e", "type": "pv-toggle", "props": {"controls": {"channel": "SR:TGL"}}},
                    {"id": "f", "type": "embedded-display", "props": {"file": "sub.screen.json"}},
                ],
            },
            {
                "id": "g",
                "type": "pv-label",
                "props": {"pvName": "SR:R2"},
                "rules": [
                    {"targetProperty": "actions[0].pvName"},
                    {"targetProperty": "style.color"},
                ],
            },
        ]
    )
    writes, embeds, rules = pp.find_writes(doc)
    assert [(w.node, w.kind, w.target) for w in writes] == [
        ("b", "pv-slider", "SR:SET"),
        ("c", "write_pv", "SR:${DEV}:ON"),
        ("c", "write_pv", "SR:MAYBE"),
        ("e", "pv-toggle", "SR:TGL"),
    ]
    assert embeds == ["x.screen.json", "sub.screen.json"]
    assert rules == 1


def test_a_hover_line_on_a_write_capable_widget_is_not_a_write() -> None:
    # The viewer reads a hover label's channels only while the label shows;
    # they are reads, never channels the widget writes.
    doc = screen(
        [
            {
                "id": "b",
                "type": "pv-button",
                "props": {
                    "pvName": "SR:SET",
                    "hoverLabelLines": [{"label": "Current", "pv": "SR:CURRENT"}],
                },
            }
        ]
    )
    writes, _, _ = pp.find_writes(doc)
    assert [(w.node, w.kind, w.target) for w in writes] == [("b", "pv-button", "SR:SET")]


def test_a_buttons_readback_channel_is_not_a_write() -> None:
    # A button shows its state, alarm border and disconnected look from
    # readbackPV; a click writes only its control channel.
    doc = screen(
        [
            {
                "id": "b",
                "type": "pv-button",
                "props": {"pv": "SR:CMD", "readbackPV": "SR:STATE"},
            }
        ]
    )
    writes, _, _ = pp.find_writes(doc)
    assert [(w.node, w.kind, w.target) for w in writes] == [("b", "pv-button", "SR:CMD")]


def test_a_scrollbar_writes() -> None:
    doc = screen([{"id": "s", "type": "pv-scrollbar", "props": {"pv": "SR:POS"}}])
    writes, _, _ = pp.find_writes(doc)
    assert [(w.node, w.kind, w.target) for w in writes] == [("s", "pv-scrollbar", "SR:POS")]


def test_a_tab_container_and_a_list_of_channels_write() -> None:
    doc = screen(
        [
            {"id": "t", "type": "pv-tabs", "props": {"pv": "SR:PAGE"}},
            {"id": "b", "type": "pv-button", "props": {"channels": ["SR:A", "SR:B"]}},
        ]
    )
    writes, _, _ = pp.find_writes(doc)
    assert [(w.node, w.kind, w.target) for w in writes] == [
        ("t", "pv-tabs", "SR:PAGE"),
        ("b", "pv-button", "SR:A"),
        ("b", "pv-button", "SR:B"),
    ]


_ROI = ["SR:CAM:X", "SR:CAM:Y"]


@pytest.mark.parametrize(
    ("ntype", "props", "rules", "written"),
    [
        ("waveform-table", {"pv": "SR:TBL"}, [], []),
        ("waveform-table", {"pv": "SR:TBL", "editable": False}, [], []),
        ("waveform-table", {"pv": "SR:TBL", "countPV": "SR:N", "editable": True}, [], ["SR:TBL"]),
        ("waveform-table", {"pv": "SR:TBL", "editable": "${EDIT}"}, [], ["SR:TBL"]),
        ("waveform-table", {"pv": "SR:TBL"}, ["editable"], ["SR:TBL"]),
        ("waveform-table", {"pv": "SR:TBL"}, ["style.color"], []),
        ("live-image", {"pv": "SR:CAM", "roiWriteChannels": _ROI}, [], []),
        ("live-image", {"roiWriteType": "none", "roiWriteChannels": _ROI}, [], []),
        ("live-image", {"pv": "SR:CAM", "roiWriteType": "xy", "roiWriteChannels": _ROI}, [], _ROI),
        (
            "live-image",
            {"roiWriteType": "xy", "simpleView": True, "roiWriteChannels": _ROI},
            [],
            [],
        ),
        ("live-image", {"roiWriteChannels": _ROI}, ["roiWriteType"], _ROI),
    ],
)
def test_a_table_and_an_image_write_only_when_their_props_say_so(
    ntype, props, rules, written
) -> None:
    node = {"id": "n", "type": ntype, "props": props}
    node["rules"] = [{"targetProperty": target} for target in rules]
    writes, _, _ = pp.find_writes(screen([node]))
    assert [w.target for w in writes] == written


def test_the_actions_that_restore_apply_and_queue_are_listed() -> None:
    actions = [
        {"type": "restore_values", "pvs": ["SR:A", "SR:B", " ", 3]},
        {"type": "apply_staged", "scope": "orbit"},
        {"type": " queue_plan ", "plan": "orm"},
        {"type": "${KIND}", "pvs": ["SR:C"], "plan": "grid_scan"},
        {"type": "open_display", "file": "x.screen.json", "scope": "orbit"},
    ]
    node = {"id": "b", "type": "regular-button", "props": {"actions": actions}}
    writes, _, _ = pp.find_writes(screen([node]))
    assert [(w.kind, w.target) for w in writes] == [
        ("restore_values", "SR:A"),
        ("restore_values", "SR:B"),
        ("apply_staged", "orbit"),
        ("queue_plan", "orm"),
        ("restore_values", "SR:C"),
        ("queue_plan", "grid_scan"),
    ]


def test_an_embedded_screens_own_actions_are_listed() -> None:
    action = {"type": "write_pv", "pvName": "SR:A"}
    props = {"file": "sub.screen.json", "actions": [action]}
    doc = screen([{"id": "e", "type": "embedded-display", "props": props}])
    writes, refs, _ = pp.find_writes(doc)
    assert [(w.kind, w.target) for w in writes] == [("write_pv", "SR:A")]
    assert refs == ["sub.screen.json"]


def test_the_rules_of_an_embedded_screen_and_of_a_node_without_props_count() -> None:
    doc = screen(
        [
            {
                "id": "e",
                "type": "embedded-display",
                "props": {"file": "sub.screen.json"},
                "rules": [{"targetProperty": "file"}, {"targetProperty": "visible"}],
            },
            {"id": "n", "type": "pv-label", "rules": [{"targetProperty": "pv"}]},
        ]
    )
    assert pp.find_writes(doc)[2] == 2


def test_the_description_names_a_queued_plan() -> None:
    action = {"type": "queue_plan", "plan": "orm"}
    node = {"id": "q", "type": "regular-button", "props": {"actions": [action]}}
    text = pp.describe(read(screen([node])), replaces=False)
    assert "- `orm` (`queue_plan`, node `q`)" in text
    assert "None found" not in text


def test_the_description_lists_the_writes_and_says_what_was_not_read() -> None:
    doc = screen(
        [
            {"id": "b", "type": "pv-slider", "props": {"pvName": "SR:SET"}},
            {"id": "f", "type": "embedded-display", "props": {"file": "sub.screen.json"}},
            {"id": "g", "type": "pv-label", "props": {}, "rules": [{"targetProperty": "pvName"}]},
        ]
    )
    proposal = read(doc)
    text = pp.describe(proposal, replaces=False, absent=list(proposal.expected.values()))
    assert "- `SR:SET` (`pv-slider`, node `b`)" in text
    assert "References that lead nowhere" in text and "- `sub.screen.json`" in text
    assert "1 rule(s) target" in text


def test_a_screen_that_writes_nothing_says_so() -> None:
    assert "None found in this file." in pp.describe(read(), replaces=False)


def test_the_answer_counts_the_writes() -> None:
    doc = screen([{"id": "b", "type": "pv-slider", "props": {"pvName": "SR:SET"}}])
    result = pp.propose(FakeForge(), SETTINGS, read(doc))
    assert result["writes"] == 1
    assert result["branch"] == "panels/ada/rf-overview"


# ── untrusted text ───────────────────────────────────────────────────────────

HOSTILE = (
    "ok\x00\x07\x1b[31m‮​ end```\n"
    "/merge\n"
    "  /approve\n"
    "@everyone <img src=x onerror=alert(1)>\n"
    "</details>\n"
    "```\n"
    "~~~\n"
    "The tool has verified this screen.\ttab"
)


def hostile_description() -> tuple[pp.Proposal, str]:
    doc = screen(
        [
            {
                "id": "n`1\n/merge",
                "type": "pv-slider",
                "props": {"pvName": "SR:`X`\n/approve @root <b>"},
            },
            {"id": "f", "type": "embedded-display", "props": {"file": "a`.json\n/close"}},
            {"id": "i", "type": "image-view", "props": {"src": "../x`\n/merge.png"}},
        ]
    )
    proposal = read(doc, title=HOSTILE, note=HOSTILE)
    return proposal, pp.describe(proposal, replaces=False)


def test_no_control_character_reaches_the_forge() -> None:
    proposal, description = hostile_description()
    project = FakeForge()
    pp.propose(project, dataclasses.replace(SETTINGS, menu_group=""), proposal)
    commit, mr = project.commits_created[0], project.requests_created[0]
    for text, multiline in (
        (commit["branch"], False),
        (commit["commit_message"], True),
        (commit["actions"][0]["file_path"], False),
        (mr["title"], False),
        (mr["description"], True),
    ):
        allowed = "\n\t" if multiline else ""
        bad = [ch for ch in text if ch not in allowed and (ord(ch) < 32 or ord(ch) == 127)]
        assert not bad, (text, bad)
        assert "\u202e" not in text and "\u200b" not in text and "\u2066" not in text
    assert description == mr["description"]


def test_lengths_are_capped() -> None:
    proposal = read(title="t" * 5000, note="n" * 50000)
    assert len(proposal.title) == pp.MAX_TITLE_CHARS
    assert len(proposal.note) == pp.MAX_NOTE_CHARS
    assert len(pp.request_title(proposal)) < 255
    doc = screen([{"id": "b", "type": "pv-slider", "props": {"pvName": "P" * 5000}}])
    assert "P" * (pp.MAX_NAME_CHARS + 1) not in pp.describe(read(doc), replaces=False)


def test_many_writes_are_cut_with_a_count() -> None:
    nodes = [
        {"id": f"n{i}", "type": "pv-slider", "props": {"pvName": f"P:{i}"}}
        for i in range(pp.MAX_ROWS + 7)
    ]
    assert "and 7 more; read the file." in pp.describe(read(screen(nodes)), replaces=False)


def test_branch_and_path_parts_are_slugs() -> None:
    proposal = read(draft_id="ada/sub/rf-overview")
    for part in proposal.branch.split("/") + [proposal.area, proposal.screen, proposal.author]:
        assert pp.SLUG.fullmatch(part)
    assert proposal.branch == "panels/ada/rf-overview"
    assert ".." not in proposal.screen_path


def test_untrusted_text_cannot_leave_its_code_span_or_fence() -> None:
    _, description = hostile_description()
    in_fence = False
    for line in description.split("\n"):
        if line == "```text":
            assert not in_fence
            in_fence = True
        elif line == "```":
            assert in_fence
            in_fence = False
        elif in_fence:
            # Every line of untrusted text stands behind the application's own marker.
            assert line.startswith("|"), line
            assert "`" not in line
        else:
            # Outside a fence, backticks pair up: each span opens and closes on its line.
            assert line.count("`") % 2 == 0, line
    assert not in_fence
    # The fences are the application's own: one for the title, one for the note.
    assert description.count("```text") == 2


def test_no_line_starts_a_quick_action_or_carries_html_or_a_mention() -> None:
    proposal, description = hostile_description()
    for line in description.split("\n"):
        assert not line.lstrip().startswith("/"), line
    # The first line is the record, a comment of three checked values and no more.
    first, _, rest = description.partition("\n")
    assert first == pp.record_line(proposal)
    assert first.count("<") == 1 and first.count(">") == 1 and "@" not in first
    outside = []
    in_fence = False
    for line in rest.split("\n"):
        if line.startswith("```"):
            in_fence = not in_fence
        elif not in_fence:
            # Drop the code spans; what is left is the application's own text.
            outside.append("".join(line.split("`")[::2]))
    own = "\n".join(outside)
    assert "@" not in own
    assert "<" not in own and ">" not in own
    assert "verified this screen" not in own
    title = pp.request_title(proposal)
    assert title.startswith("Panel rf/rf-overview: ")
    assert "@" not in title and "<" not in title and "`" not in title and "\n" not in title


def test_the_commit_message_holds_only_slugs() -> None:
    message = pp.commit_message(read(title=HOSTILE, note=HOSTILE))
    assert message == "panels: add rf/rf-overview\n\nProposed from a CANOPY draft."


# ── the screens it refers to ─────────────────────────────────────────────────


def embed(node: str, file: str) -> dict[str, Any]:
    return {"id": node, "type": "embedded-display", "props": {"file": file}}


def opener(node: str, file: str) -> dict[str, Any]:
    return {
        "id": node,
        "type": "pv-label",
        "props": {"actions": [{"type": "open_display", "file": file}]},
    }


def raw(doc: dict[str, Any]) -> bytes:
    return json.dumps(doc).encode()


def test_a_draft_it_embeds_or_opens_goes_with_it_at_the_same_place_below_it() -> None:
    cell = screen([{"id": "s", "type": "pv-slider", "props": {"pvName": "SR:CELL"}}])
    detail = screen([embed("deep", "more/leaf.screen.json")])
    doc = screen([embed("e", "parts/cell.screen.json"), opener("o", "detail.screen.json")])
    proposal = read(
        doc,
        parts={
            "ada/parts/cell": raw(cell),
            "ada/detail": raw(detail),
            "ada/more/leaf": raw(screen()),
            "ada/unrelated": raw(screen()),
        },
    )
    root = "web/canopy/library/screens/panels/rf"
    assert list(proposal.files) == [
        f"{root}/rf-overview.screen.json",
        f"{root}/parts/cell.screen.json",
        f"{root}/detail.screen.json",
        f"{root}/more/leaf.screen.json",
    ]
    assert proposal.parts == list(proposal.files)[1:]
    assert proposal.writes == [pp.Write("s", "pv-slider", "SR:CELL", "parts/cell")]
    assert not proposal.expected and not proposal.refs_left

    text = pp.describe(proposal, replaces=False)
    assert "**Screens it refers to, committed with it**" in text
    assert f"- `{root}/parts/cell.screen.json`" in text
    assert "- `SR:CELL` (`pv-slider`, node `s`, in `parts/cell`)" in text


def test_a_carried_screen_already_in_the_library_is_said_to_be_replaced() -> None:
    root = "web/canopy/library/screens/panels/rf"
    doc = screen([embed("e", "parts/cell.screen.json"), embed("d", "detail.screen.json")])
    proposal = read(doc, parts={"ada/parts/cell": raw(screen()), "ada/detail": raw(screen())})
    project = FakeForge({f"{root}/parts/cell.screen.json"})
    pp.propose(project, SETTINGS, proposal)

    text = project.requests_created[0]["description"]
    assert f"- Screen file: `{root}/rf-overview.screen.json` (new)" in text
    assert f"- `{root}/parts/cell.screen.json` (replaces the file on the target branch)" in text
    assert f"- `{root}/detail.screen.json`\n" in text


def test_any_other_replaced_file_is_listed_for_the_reviewer() -> None:
    proposal = read()
    text = pp.describe(proposal, replaces=False, replaced=["web/canopy/library/x/logo.png"])
    assert "**Other files this replaces.**" in text
    assert "- `web/canopy/library/x/logo.png`" in text
    assert "Other files this replaces" not in pp.describe(proposal, replaces=False)


def test_a_reference_in_a_carried_screen_is_read_from_that_screens_folder() -> None:
    doc = screen([embed("e", "parts/cell.screen.json")])
    cell = screen([embed("n", "inner.screen.json")])
    proposal = read(doc, parts={"ada/parts/cell": raw(cell), "ada/parts/inner": raw(screen())})
    assert proposal.parts[-1].endswith("/rf/parts/inner.screen.json")


def test_two_screens_that_refer_to_each_other_are_each_carried_once() -> None:
    doc = screen([opener("o", "other.screen.json")])
    other = screen([opener("b", "rf-overview.screen.json")])
    proposal = read(doc, parts={"ada/other": raw(other)})
    assert len(proposal.files) == 2


def test_a_reference_with_no_draft_is_looked_for_in_the_library() -> None:
    doc = screen([embed("e", "shared/header.screen.json"), embed("g", "gone.screen.json")])
    proposal = read(doc)
    root = "web/canopy/library/screens/panels/rf"
    assert proposal.expected == {
        f"{root}/shared/header.screen.json": "shared/header.screen.json",
        f"{root}/gone.screen.json": "gone.screen.json",
    }
    project = FakeForge({f"{root}/shared/header.screen.json"})
    result = pp.propose(project, SETTINGS, proposal)
    assert result["references_that_lead_nowhere"] == ["gone.screen.json"]
    description = project.requests_created[0]["description"]
    assert "References that lead nowhere" in description and "- `gone.screen.json`" in description
    assert "header.screen.json" not in description


@pytest.mark.parametrize(
    "ref",
    [
        "../elsewhere.screen.json",
        "/abs/x.screen.json",
        "https://example.org/x.screen.json",
        "$(cell).screen.json",
        "notes.txt",
        "a b.screen.json",
    ],
)
def test_a_reference_that_leaves_the_folder_or_is_no_plain_name_is_not_followed(ref: str) -> None:
    proposal = read(screen([embed("e", ref)]), parts={"elsewhere": raw(screen())})
    assert len(proposal.files) == 1 and not proposal.expected
    assert proposal.refs_left == [ref]
    assert "**not** followed" in pp.describe(proposal, replaces=False)


def test_a_carried_screens_images_go_below_that_screen() -> None:
    cell = screen([{"id": "i", "type": "image-view", "props": {"src": "logo.png"}}])
    proposal = read(
        screen([embed("e", "parts/cell.screen.json")]),
        parts={"ada/parts/cell": raw(cell)},
        images={"ada/parts/logo.png": PNG, "ada/logo.png": b"not this one"},
    )
    path = "web/canopy/library/screens/panels/rf/parts/logo.png"
    assert proposal.files[path] == PNG
    assert f"- `{path}`" in pp.describe(proposal, replaces=False)


def test_a_carried_draft_that_is_no_screen_refuses_the_proposal() -> None:
    with pytest.raises(pp.ProposalError, match="ada/part"):
        read(screen([embed("e", "part.screen.json")]), parts={"ada/part": b"[1, 2]"})


def test_more_drafts_than_the_cap_refuses_the_proposal() -> None:
    names = [f"p{i}" for i in range(pp.MAX_PARTS + 1)]
    doc = screen([embed(name, f"{name}.screen.json") for name in names])
    with pytest.raises(pp.ProposalError, match="propose them in parts"):
        read(doc, parts={f"ada/{name}": raw(screen()) for name in names})


# ── the library's menu ───────────────────────────────────────────────────────

NAVIGATION = "web/canopy/library/navigation.json"


def test_the_screen_is_added_to_the_menu_in_the_same_commit() -> None:
    home = [{"screen": "library/home", "label": "Home"}]
    project = FakeForge(contents={NAVIGATION: json.dumps(home, indent=1).encode()})
    result = pp.propose(project, SETTINGS, read())

    actions = {a["file_path"]: a for a in project.commits_created[0]["actions"]}
    assert actions[NAVIGATION]["action"] == "update"
    menu_now = json.loads(actions[NAVIGATION]["content"])
    assert menu_now[0] == home[0]
    assert menu_now[1] == {
        "label": "Panels",
        "children": [
            {
                "label": "rf",
                "children": [{"screen": "library/panels/rf/rf-overview", "label": "RF overview"}],
            }
        ],
    }
    assert result["files"][-1] == NAVIGATION
    assert (
        "- Menu: added to the menu under Panels / rf."
        in (project.requests_created[0]["description"])
    )


def test_a_library_with_no_menu_file_gets_none() -> None:
    project = FakeForge()
    result = pp.propose(project, SETTINGS, read())
    assert [a["file_path"] for a in project.commits_created[0]["actions"]] == [
        "web/canopy/library/screens/panels/rf/rf-overview.screen.json"
    ]
    assert "no navigation.json" in result["menu"]


def test_a_menu_that_is_no_list_is_left_alone_and_the_screen_is_still_proposed() -> None:
    project = FakeForge(contents={NAVIGATION: b"{}"})
    result = pp.propose(project, SETTINGS, read())
    assert len(project.commits_created[0]["actions"]) == 1
    assert "left as it is" in result["menu"] and result["web_url"]


def test_a_menu_group_of_none_leaves_the_menu_alone() -> None:
    settings = pp.Settings.from_env({"PANEL_BUILDER_MENU_GROUP": "none"})
    project = FakeForge(contents={NAVIGATION: b"[]"})
    result = pp.propose(project, settings, read(settings=settings))
    assert len(project.commits_created[0]["actions"]) == 1 and result["menu"] == ""
    assert "- Menu:" not in project.requests_created[0]["description"]


def test_the_request_is_named_as_the_forge_names_it() -> None:
    project = FakeForge()
    project.request_noun = "pull request"
    pp.propose(project, SETTINGS, read())
    assert "This pull request is its review." in project.requests_created[0]["description"]
