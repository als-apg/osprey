"""The entries that retire the instruction keys and a build's own rule files.

``drop-instruction-keys`` deletes the keys that selected OSPREY's instruction
texts. ``rule-files-to-agent-rules`` moves every rule file a build holds as the
deployment's own into ``agent/rules/``, and
``rule-files-to-agent-rules-by-hand`` names each text the move left, so no text
a person wrote is lost. The entries' own examples cover the plain cases.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import jinja2
import pytest
import yaml

from osprey.cli.build_profile_load import load_profile
from osprey.cli.profile_conventions import deployment_piece_problems, validate_convention_sources
from osprey.cli.templates.claude_code import owned_rule_files
from osprey.cli.templates.manager import TemplateManager
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_connectors.errors import BuildProfileError
from osprey_facility.ledger import load_entry_function
from tests._builds import Restorable, init_project, run_build
from tests.upgrade.entry_steps import apply_step, write_files

TESTS = Path(__file__).resolve().parents[1]
EARLIER_SEEDED_FACILITY = TESTS / "cli" / "fixtures" / "earlier_seeded_facility.md.j2"
PREVIOUS_TIERS = sorted((TESTS / "fixtures" / "previous_release_repo").glob("*/*.yml"))

plan_keys = load_entry_function(
    DEPLOYMENT_ENTRIES / "015-drop-instruction-keys" / "step.py", "plan"
)
plan_rules = load_entry_function(
    DEPLOYMENT_ENTRIES / "016-rule-files-to-agent-rules" / "step.py", "plan"
)
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "026-rule-files-to-agent-rules-by-hand" / "check.py", "remaining"
)

FACILITY = "---\nsummary: The operator's guidance\n---\n\n# Facility\n\nTwelve sectors.\n"
SAFETY = "# Safety Rules\n\nNever move the kicker without the shift lead.\n"
OPS = "---\ndescription: The ops crew\n---\n\n# Beam ops\n\nOur own rule.\n"


def _read(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def _config(*claims: str, **more: Any) -> str:
    return yaml.safe_dump({"scaffold": {"user_owned": list(claims)}, **more}, sort_keys=False)


def _claims(render: Path) -> list[str]:
    return yaml.safe_load(_read(render / "config.yml"))["scaffold"]["user_owned"]


def _meta(path: Path) -> tuple[dict[str, Any], str]:
    text = _read(path)
    assert text.startswith("---\n")
    head, _, body = text[4:].partition("\n---\n")
    return yaml.safe_load(head), body.lstrip("\n")


# ── The keys that selected OSPREY's texts ────────────────────────────────────


def _after_keys(root: Path, text: str) -> str:
    write_files(root, {"profile.yml": text})
    apply_step(plan_keys, root)
    return _read(root / "profile.yml")


@pytest.mark.parametrize(
    ("text", "after"),
    [
        ("name: x\nrules:\n", "name: x\n"),
        ("name: x\nrules: []\n", "name: x\n"),
        ("name: x\nrules: facility", "name: x\n"),
        ("name: x\nrules:\n- safety\n# inside\n- timezone\nskills: []\n", "name: x\nskills: []\n"),
        ("'rules': [a]\nname: x\n", "name: x\n"),
        ("{name: x, rules: [a, b], skills: []}\n", "{name: x, skills: []}\n"),
        ("{name: x, exclude: {rules: [a]}}\n", "{name: x}\n"),
        ("exclude: {}\nname: x\nrules: [a]\n", "exclude: {}\nname: x\n"),
        ("name: x\nexclude:\n  skills: [b]\n  rules: [a]\n", "name: x\nexclude:\n  skills: [b]\n"),
        ("rules: [a]\n", "{}\n"),
        ("name: x\r\nrules:\r\n  - a\r\nskills: []\r\n", "name: x\r\nskills: []\r\n"),
        (
            "name: x\nskills:\n  - a\n\n# about skills\n\n# about rules\nrules: [b]\n\n# last\n",
            "name: x\nskills:\n  - a\n\n# about skills\n\n# last\n",
        ),
    ],
)
def test_each_retired_key_goes_and_every_other_byte_stays(
    text: str, after: str, tmp_path: Path
) -> None:
    assert _after_keys(tmp_path, text) == after


@pytest.mark.parametrize(
    "text",
    [
        "name: x\nconfig:\n  rules: [a]\n  exclude:\n    rules: [a]\n",
        "name: x\nskills: [rules, claude_md_template]\n",
        "name: x\nexclude: rules\n",
    ],
    ids=["nested", "a-value", "not-a-mapping"],
)
def test_a_document_without_the_keys_is_left(text: str, tmp_path: Path) -> None:
    assert _after_keys(tmp_path, text) == text


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("name: x\nrules: &kept [a]\nskills: *kept\n", "holds `rules` in a block an anchor"),
        ("- rules: [a]\n", "cannot be read and seems to hold `rules`"),
        ("exclude:\n- rules: [a]\n", "cannot be read and seems to hold `exclude: rules`"),
    ],
    ids=["anchor-used-elsewhere", "a-list", "exclude-in-a-list"],
)
def test_a_document_that_cannot_lose_a_key_is_named_and_left(
    text: str, why: str, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=f"`profile.yml` {why}"):
        _after_keys(tmp_path, text)
    assert _read(tmp_path / "profile.yml") == text


def test_an_unreadable_document_that_holds_a_key_is_named_and_left(tmp_path: Path) -> None:
    text = "name: x\nrules: [a\n"
    with pytest.raises(ValueError, match="`profile.yml` cannot be read"):
        _after_keys(tmp_path, text)
    assert _read(tmp_path / "profile.yml") == text


def test_the_keys_go_from_every_layer_variant_and_base_in_the_repository(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    old = "name: x\nclaude_md_template: CLAUDE.md.j2\n"
    write_files(
        root,
        {
            "profile.yml": "name: x\nextends: [bases/one.yml, ../outside.yml]\n",
            "bases/one.yml": "extends: two.yml\nrules: [a]\n",
            "bases/two.yml": old,
            "bases/unused.yml": old,
            "tiers/readonly.yml": old,
            "profiles/night.yaml": old,
            "tiers/.hidden.yml": old,
        },
    )
    write_files(tmp_path, {"outside.yml": old})

    assert apply_step(plan_keys, root) == [
        "bases/one.yml",
        "bases/two.yml",
        "profiles/night.yaml",
        "tiers/readonly.yml",
    ]
    assert _read(tmp_path / "outside.yml") == old


def test_a_link_and_a_file_of_another_repository_that_hold_a_key_are_named(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    old = "name: x\nclaude_md_template: CLAUDE.md.j2\n"
    write_files(
        root,
        {
            "profile.yml": "extends: machine/base.yml\nrules: [a]\n",
            "machine/.git": "gitdir: elsewhere\n",
            "machine/base.yml": old,
            "tiers/ops.yml": "name: Ops\n",
        },
    )
    write_files(tmp_path, {"outside.yml": old})
    (root / "tiers" / "linked.yml").symlink_to(tmp_path / "outside.yml")
    with pytest.raises(ValueError) as refused:
        apply_step(plan_keys, root)
    for file in ("machine/base.yml", "tiers/linked.yml"):
        assert f"`{file}` holds `claude_md_template` and is a link or a file" in str(refused.value)
    assert "`profile.yml`" not in str(refused.value)


@pytest.mark.parametrize("tier", PREVIOUS_TIERS, ids=lambda path: path.name)
def test_a_login_file_of_the_previous_release_loses_the_retired_keys_alone(
    tier: Path, tmp_path: Path
) -> None:
    text = _read(tier)
    before = yaml.safe_load(text)
    expected = {k: v for k, v in before.items() if k not in ("rules", "claude_md_template")}
    if "exclude" in before:
        expected["exclude"] = {k: v for k, v in before["exclude"].items() if k != "rules"}
        if not expected["exclude"]:
            del expected["exclude"]
    write_files(tmp_path, {f"tiers/{tier.name}": text})

    changed = apply_step(plan_keys, tmp_path)

    assert bool(changed) == (expected != before)
    after = _read(tmp_path / "tiers" / tier.name)
    assert yaml.safe_load(after) == expected
    kept = after.splitlines()
    lines = iter(text.splitlines())
    assert all(line in lines for line in kept), "the step only deletes lines"


def test_a_refused_profile_loads_after_the_step(tmp_path: Path) -> None:
    root = write_files(
        tmp_path,
        {
            "facility/.keep": "",
            "profile.yml": "name: p\nrules: [safety]\nclaude_md_template: CLAUDE.md.j2\n",
        },
    )
    with pytest.raises(
        BuildProfileError, match=r"Unknown profile key.*'claude_md_template', 'rules'"
    ):
        load_profile(root / "profile.yml")

    apply_step(plan_keys, root)

    load_profile(root / "profile.yml")


# ── A build's own rule files ─────────────────────────────────────────────────


def test_own_files_move_and_nothing_else_does(tmp_path: Path) -> None:
    root = write_files(
        tmp_path,
        {
            "build/config.yml": _config("rules/safety", "rules/ops", "claude-md", "skills/mine"),
            "build/.claude/rules/facility.md": FACILITY,
            "build/.claude/rules/safety.md": SAFETY,
            "build/.claude/rules/ops/beam.md": OPS,
            "build/.claude/rules/ops/table.csv": "a,b\n",
            "build/.claude/rules/workflows.md": "OSPREY's copy.\n",
        },
    )
    facts = plan_rules.__globals__["_FACTS"]

    apply_step(plan_rules, root)

    pieces = root / "agent" / "rules"
    assert _meta(pieces / "facility.md") == (
        {"based_on": facts["facility"]},
        "# Facility\n\nTwelve sectors.\n",
    )
    assert _meta(pieces / "safety.md") == ({"based_on": facts["safety"]}, SAFETY)
    assert _read(pieces / "ops" / "beam.md") == OPS
    assert _read(pieces / "ops" / "table.csv") == "a,b\n"
    left = [p.name for p in (root / "build" / ".claude" / "rules").rglob("*") if p.is_file()]
    assert left == ["workflows.md"]
    assert _claims(root / "build") == ["skills/mine"]
    assert owned_rule_files(root / "build", ["skills/mine"]) == []
    beam, table = remaining(root)
    assert "`agent/rules/ops/beam.md` is in a subdirectory" in beam
    assert "`agent/rules/ops/table.csv` is not a Markdown file" in table


@pytest.mark.parametrize("agents", [[], ["facility-knowledge-graph"]], ids=["plain", "graph"])
def test_the_facility_description_a_build_wrote_is_not_the_deployments(
    agents: list[str], tmp_path: Path
) -> None:
    source = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(
        _read(EARLIER_SEEDED_FACILITY)
    )
    root = write_files(
        tmp_path,
        {
            "build/config.yml": "project_name: x\n",
            "build/.claude/rules/facility.md": source.render(enabled_agents=agents),
        },
    )
    assert plan_rules(root) == {}
    assert remaining(root) == []


def test_a_login_render_is_read_where_the_build_names_it(tmp_path: Path) -> None:
    renders = {
        "night": {"project_path": "build/x-night"},
        "gone": {"project_path": "build/x-gone"},
        "outside": {"project_path": "../elsewhere"},
        "bare": None,
    }
    root = tmp_path / "repo"
    own = {"config.yml": _config("rules/ops"), ".claude/rules/ops.md": OPS}
    write_files(
        root / "build",
        {"config.yml": _config(modules={"web_terminals": {"renders": renders}})},
    )
    write_files(root / "build" / "x-night", own)
    write_files(root / "build" / "x-unnamed", own)
    write_files(tmp_path / "elsewhere", own)

    assert apply_step(plan_rules, root) == [
        "agent/rules/ops.md",
        "build/x-night/.claude/rules/ops.md",
        "build/x-night/config.yml",
    ]


def test_two_builds_holding_different_texts_keep_the_second(tmp_path: Path) -> None:
    renders = {"night": {"project_path": "build/night"}, "day": {"project_path": "build/day"}}
    root = write_files(
        tmp_path,
        {
            "build/config.yml": _config(
                "rules/ops", modules={"web_terminals": {"renders": renders}}
            ),
            "build/.claude/rules/ops.md": OPS,
            "build/night/config.yml": _config("rules/ops"),
            "build/night/.claude/rules/ops.md": OPS.replace("Our", "The night shift's"),
            "build/day/config.yml": _config("rules/ops"),
            "build/day/.claude/rules/ops.md": OPS,
        },
    )

    apply_step(plan_rules, root)

    assert _read(root / "agent" / "rules" / "ops.md") == OPS
    assert not (root / "build" / "day" / ".claude").exists()
    assert "night shift" in _read(root / "build" / "night" / ".claude" / "rules" / "ops.md")
    assert _claims(root / "build" / "night") == ["rules/ops"]
    (sentence,) = remaining(root)
    assert "`build/night/.claude/rules/ops.md`" in sentence
    assert "merge the two into `agent/rules/ops.md`" in sentence


@pytest.mark.parametrize("claim", ["rules", "rules/ops", "rules/ops/beam"])
def test_the_entry_that_owns_a_file_left_behind_stays(claim: str, tmp_path: Path) -> None:
    root = write_files(
        tmp_path,
        {
            "agent/rules/ops/beam.md": "Other text.\n",
            "build/config.yml": _config(claim, "rules/timezone"),
            "build/.osprey-manifest.json": json.dumps({"user_owned": {claim: {}, "rules/x": {}}}),
            "build/.claude/rules/ops/beam.md": OPS,
        },
    )

    apply_step(plan_rules, root)

    assert _claims(root / "build") == [claim]
    manifest = json.loads(_read(root / "build" / ".osprey-manifest.json"))
    assert manifest["user_owned"] == {claim: {}}
    in_build, in_pieces = remaining(root)
    assert "`build/.claude/rules/ops/beam.md` is your own" in in_build
    assert "make it one Markdown file directly in `agent/rules/`" in in_build
    assert "`agent/rules/ops/beam.md` is in a subdirectory" in in_pieces


def test_a_copy_is_the_same_whatever_its_frontmatter_and_an_own_rule_is_not(tmp_path: Path) -> None:
    root = write_files(
        tmp_path,
        {
            "agent/rules/safety.md": f"---\nsummary: S\n---\n\n{SAFETY}",
            "agent/rules/ops.md": OPS.replace("ops crew", "other crew"),
            "build/config.yml": _config("rules/safety", "rules/ops"),
            "build/.claude/rules/safety.md": SAFETY,
            "build/.claude/rules/ops.md": OPS,
        },
    )

    apply_step(plan_rules, root)

    assert not (root / "build" / ".claude" / "rules" / "safety.md").exists()
    assert list(_meta(root / "agent" / "rules" / "safety.md")[0]) == ["based_on"]
    assert "other crew" in _read(root / "agent" / "rules" / "ops.md")
    assert _read(root / "build" / ".claude" / "rules" / "ops.md") == OPS
    assert len(remaining(root)) == 1


@pytest.mark.parametrize(
    ("spelled", "left"),
    [
        ("scaffold: {user_owned: [rules/a, skills/b]}\n", "scaffold: {user_owned: [skills/b]}\n"),
        ("scaffold:\n  user_owned: [rules/a]\n", "scaffold:\n  user_owned: []\n"),
        (
            "scaffold:\n  user_owned:\n  - rules/a # mine\n  - skills/b # kept\nx: 1\n",
            "scaffold:\n  user_owned:\n  - skills/b # kept\nx: 1\n",
        ),
        (
            "scaffold:\n  user_owned:\n    - rules/a\n    - rules/c\n\n# next\nx: 1\n",
            "scaffold:\n  user_owned: []\n\n# next\nx: 1\n",
        ),
    ],
)
def test_the_ownership_list_loses_its_rule_entries_and_nothing_else(
    spelled: str, left: str, tmp_path: Path
) -> None:
    root = write_files(tmp_path, {"build/config.yml": spelled})
    apply_step(plan_rules, root)
    assert _read(root / "build" / "config.yml") == left


def test_line_ends_and_a_stated_based_on_are_kept(tmp_path: Path) -> None:
    stated = "---\nbased_on: 0f\naudience: main\n---\n\nMine.\n"
    crlf = "---\r\nsummary: S\r\n---\r\n\r\nAsk first.\r\n"
    root = write_files(
        tmp_path, {"agent/rules/safety.md": stated, "agent/rules/workflows.md": crlf}
    )

    assert apply_step(plan_rules, root) == ["agent/rules/workflows.md"]

    text = _read(root / "agent" / "rules" / "workflows.md")
    assert text.startswith("---\r\nbased_on: ")
    assert text.endswith("\r\n---\r\n\r\nAsk first.\r\n")
    assert "\n" not in text.replace("\r\n", "")


# ── A claimed CLAUDE.md ──────────────────────────────────────────────────────

KEPT = "var/agent_data/claude-md/build/CLAUDE.md"


def _claimed(root: Path) -> Path:
    return write_files(
        root,
        {
            "build/config.yml": "project_name: x\n",
            "build/.osprey-manifest.json": json.dumps({"user_owned": {"claude-md-logbook": {}}}),
            "build/CLAUDE.md": "Ours.\n",
        },
    )


def test_a_claimed_claude_md_is_kept_and_named_until_its_copy_is_gone(tmp_path: Path) -> None:
    root = _claimed(tmp_path)

    assert apply_step(plan_rules, root) == ["build/.osprey-manifest.json", KEPT]

    assert _read(root / KEPT) == _read(root / "build" / "CLAUDE.md") == "Ours.\n"
    assert json.loads(_read(root / "build" / ".osprey-manifest.json")) == {}
    (sentence,) = remaining(root)
    assert f"`{KEPT}`" in sentence
    (root / KEPT).unlink()
    assert remaining(root) == []


def test_a_claimed_claude_md_never_replaces_an_earlier_copy(tmp_path: Path) -> None:
    root = write_files(_claimed(tmp_path), {KEPT: "An earlier text.\n"})

    assert plan_rules(root) == {}

    assert [KEPT in left for left in remaining(root)] == [False, True]
    assert "`build/CLAUDE.md` is your own text" in remaining(root)[0]


# ── What the step cannot reach ───────────────────────────────────────────────


@pytest.mark.parametrize("case", ["git", "build-link", "pieces-link", "not-text"])
def test_a_file_out_of_reach_is_left_and_named(case: str, tmp_path: Path) -> None:
    root = write_files(
        tmp_path / "repo",
        {
            "build/config.yml": _config("rules/ops"),
            "build/.claude/rules/ops.md": OPS,
        },
    )
    if case == "git":
        (root / "build" / ".git").mkdir()
    elif case == "build-link":
        (root / "build").rename(tmp_path / "elsewhere")
        (root / "build").symlink_to(tmp_path / "elsewhere")
    elif case == "pieces-link":
        (tmp_path / "pieces").mkdir()
        (root / "agent").symlink_to(tmp_path / "pieces")
    else:
        (root / "build" / ".claude" / "rules" / "ops.md").write_bytes(b"\xff\xfe\x00")

    assert plan_rules(root) == {}

    assert remaining(root) == [
        "`build/.claude/rules/ops.md` is your own text; move it to `agent/rules/ops.md`"
    ]


@pytest.mark.parametrize(
    "config",
    [
        "- scaffold: {user_owned: [rules/ops]}\n",
        "scaffold: [{user_owned: [rules/ops]}]\n",
        "scaffold: {user_owned: rules/ops}\n",
        "scaffold: {user_owned: [[rules/ops]]}\n",
        "modules: {web_terminals: {renders: [{project_path: build/night}]}}\n",
    ],
)
def test_a_build_configuration_of_the_wrong_shape_moves_nothing_and_is_named(
    tmp_path: Path, config: str
) -> None:
    root = write_files(tmp_path, {"build/config.yml": config, "build/.claude/rules/ops.md": OPS})
    assert plan_rules(root) == {}
    assert [left.partition(",")[0] for left in remaining(root)] == [
        "`build/config.yml` cannot be read"
    ]


def test_a_repository_never_built_has_no_work(tmp_path: Path) -> None:
    root = write_files(tmp_path, {"profile.yml": "name: x\n", "agent/rules/ours.md": "Ours.\n"})
    assert plan_rules(root) == {}
    assert remaining(root) == []


# ── What `agent/rules/` refuses ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("rel", "refused"),
    [
        ("beam.md", False),
        ("ops/beam.md", True),
        ("ops/night/beam.md", True),
        ("table.csv", True),
        ("ops/table.csv", True),
        ("beam.MD", True),
        ("beam.markdown", True),
        ("beam", True),
        (".keep", False),
        ("ops/.keep", False),
        (".drafts/beam.md", False),
    ],
)
def test_a_file_is_named_exactly_when_the_build_refuses_its_place_or_kind(
    rel: str, refused: bool, tmp_path: Path
) -> None:
    root = write_files(tmp_path, {f"agent/rules/{rel}": "Announce every dump.\n"})

    left = remaining(root)

    if not refused:
        assert left == []
        validate_convention_sources(root)
        return
    (sentence,) = left
    assert f"`agent/rules/{rel}`" in sentence
    with pytest.raises(BuildProfileError) as refusal:
        validate_convention_sources(root)
    assert f"agent/rules/{rel}" in str(refusal.value)


#: One file, or more where the rule has several forms, per rule the build has
#: for a file in ``agent/rules/``, each with what the check says about it.
REFUSED_TEXTS = {
    "Beam_Notes.md": ("Text.\n", "lower-case words joined by hyphens"),
    "beam notes.md": ("Text.\n", "lower-case words joined by hyphens"),
    "notes-.md": ("Text.\n", "lower-case words joined by hyphens"),
    "person-alice.md": ("Text.\n", "`agent/context/alice/extra.md`"),
    "web-terminal-base.md": ("Text.\n", "`agent/context/base.md`"),
    "skill-pyaml-tools-views.md": ("Text.\n", "OSPREY computes"),
    "latin.md": (b"Gerauschlos \xe4\n", "UTF-8"),
    "open-list.md": ("---\naudience: [main\n---\n\nText.\n", "not a YAML mapping"),
    "a-list.md": ("---\n- one\n---\n\nText.\n", "not a YAML mapping"),
    "just-words.md": ("---\nsome words\n---\n\nText.\n", "not a YAML mapping"),
    "empty.md": ("", "has no text"),
    "blank.md": ("\n  \n", "has no text"),
    "header-only.md": ("---\naudience: main\n---\n\n", "has no text"),
    "safety.md": ("---\nbased_on: 0f\nread: always\n---\n\nText.\n", "remove `read`"),
    "facility.md": ("---\nsummary: S\n---\n\nText.\n", "with `based_on: "),
    "helper-logbook-search.md": ("---\naudience: main\n---\n\nText.\n", "remove `audience`"),
    "a-variable.md": ("Hello {{ name }}.\n", "`{{`"),
    "a-branch.md": ("{% if x %}\n", "`{%`"),
    "a-note.md": ("{# x #}\n", "`{#`"),
    "two-keys.md": ("---\npaths: x\nglobs: y\n---\n\nText.\n", "remove `globs`, `paths`"),
    "copied.md": ("---\nbased_on: 0f\n---\n\nText.\n", "remove `based_on`"),
    "audience.md": ("---\naudience: helpers\n---\n\nText.\n", "`audience`"),
    "no-audience.md": ("---\naudience:\n---\n\nText.\n", "`audience`"),
    "read.md": ("---\nread: sometimes\n---\n\nText.\n", "`read`"),
    "on-demand.md": ("---\nread: on-demand\n---\n\nText.\n", "`audience: main`"),
    "description.md": ("---\ndescription: [a]\n---\n\nText.\n", "`description`"),
    "no-first-line.md": ("###\n\n#\n", "`description`"),
    "logins.md": ("---\nlogins: operator\n---\n\nText.\n", "`logins`"),
    "no-logins.md": ("---\nlogins: []\n---\n\nText.\n", "`logins`"),
}

ACCEPTED_TEXTS = {
    "ours.md": "Announce every dump.\n",
    "crlf.md": "---\r\naudience: main\r\n---\r\n\r\nText.\r\n",
    "handover.md": "---\naudience: main\nread: on-demand\ndescription: Shifts\nlogins: [ops]\n---\n\nX.\n",
    "described.md": "---\ndescription: Two rules\n---\n\n###\n",
    "empty-header.md": "---\n# nothing set\n---\n\nText.\n",
    "a-rule-line.md": "Text.\n\n---\npaths: x\n---\n\nText.\n",
    "a-brace.md": "Ask {facility_name} for a set {a, b}.\n",
    "safety.md": "---\nbased_on: 0f\n---\n\nText.\n",
    "timezone.md": "Text.\n",
    "workflows.md": "---\n# nothing set\n---\n\nText.\n",
    "helper-logbook-search.md": "---\nbased_on: 0f\n---\n\nText.\n",
}


def _lay(root: Path, texts: dict[str, str | bytes]) -> Path:
    for name, text in texts.items():
        path = root / "agent" / "rules" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    return root


def _build_refuses(root: Path) -> bool:
    try:
        return bool(deployment_piece_problems(root))
    except UnicodeDecodeError:
        return True


def test_the_check_names_the_files_the_build_refuses(tmp_path: Path) -> None:
    texts = {name: text for name, (text, _) in REFUSED_TEXTS.items()}
    texts |= {name: text for name, text in ACCEPTED_TEXTS.items() if name not in texts}
    refused = {name for name in texts if _build_refuses(_lay(tmp_path / name, {name: texts[name]}))}

    left = remaining(_lay(tmp_path / "all", texts))

    assert {sentence.split("`")[1].removeprefix("agent/rules/") for sentence in left} == refused
    assert refused == set(REFUSED_TEXTS)


@pytest.mark.parametrize("name", REFUSED_TEXTS)
def test_the_sentence_says_what_to_do(name: str, tmp_path: Path) -> None:
    text, says = REFUSED_TEXTS[name]
    (sentence,) = remaining(_lay(tmp_path, {name: text}))
    assert sentence.startswith(f"`agent/rules/{name}` ")
    assert says in sentence


def test_a_folder_the_build_accepts_is_not_named(tmp_path: Path) -> None:
    root = _lay(tmp_path, ACCEPTED_TEXTS)
    validate_convention_sources(root)
    assert remaining(root) == []


def test_every_problem_of_one_file_is_named(tmp_path: Path) -> None:
    root = _lay(tmp_path, {"notes.md": "---\nread: x\nlogins: y\n---\n\n{{ a }} {% b %}\n"})
    text = " ".join(remaining(root))
    assert all(what in text for what in ("`{{`", "`{%`", "`read`", "`logins`"))


def test_the_name_of_the_retired_web_terminal_text_is_refused(tmp_path: Path) -> None:
    root = _lay(tmp_path, {"web-terminal-context.md": "Text.\n"})
    with pytest.raises(BuildProfileError, match=r"agent/rules/web-terminal-context\.md"):
        validate_convention_sources(root)
    (sentence,) = remaining(root)
    assert "`agent/rules/web-terminal-context.md`" in sentence


def test_a_file_in_place_of_the_folder_is_named(tmp_path: Path) -> None:
    root = write_files(tmp_path, {"agent/rules": "Text.\n"})
    with pytest.raises(BuildProfileError, match="agent/rules is a file"):
        validate_convention_sources(root)
    (sentence,) = remaining(root)
    assert sentence.startswith("`agent/rules` is a file")


# ── A whole deployment ───────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def _built(tmp_path_factory: pytest.TempPathFactory) -> Restorable:
    def make(parent: Path) -> tuple[Path, object]:
        repo = init_project(parent, "demo", "rules-agent")
        built = run_build(repo)
        assert built.exit_code == 0, built.output
        return repo, built

    return Restorable(tmp_path_factory.mktemp("rules-agent"), make)


def test_an_older_deployment_builds_after_both_steps_with_its_own_texts(_built: Restorable) -> None:
    repo = _built.restore()
    profile = repo / "profile.yml"
    profile.write_text(
        _read(profile)
        + textwrap.dedent("""
            # The facility rules.
            rules:
              - safety  # Core safety rules
              - rules/facility

            claude_md_template: CLAUDE.md.j2
            """),
        encoding="utf-8",
    )
    render = repo / "build"
    (repo / "agent" / "rules" / "facility.md").unlink()
    write_files(
        render / ".claude" / "rules",
        {"facility.md": FACILITY, "safety.md": SAFETY, "workflows.md": "Nobody's.\n"},
    )
    config = yaml.safe_load(_read(render / "config.yml"))
    config.setdefault("scaffold", {})["user_owned"] = ["rules/safety", "skills/mine"]
    (render / "config.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    apply_step(plan_keys, repo)
    apply_step(plan_rules, repo)

    assert remaining(repo) == []
    assert "# The facility rules." not in _read(profile)
    TemplateManager().regen_if_drift(render)
    assert not (render / ".claude" / "rules").exists()
    rebuilt = run_build(repo)
    assert rebuilt.exit_code == 0, rebuilt.output
    claude_md = _read(render / "CLAUDE.md")
    assert "Twelve sectors." in claude_md
    assert "Never move the kicker without the shift lead." in claude_md
