"""Tests for the stdlib-only approval-prompt renderer ``osprey_prompt_render``.

The module is a helper imported by the hooks rather than invoked as a script, so
it is tested by direct import through the ``hook_module`` seam.

The contract under test: a template may only substitute ``input.*`` and
``state.*`` values, optionally with ``| default("..")``; every other construct
refuses the template. Every substituted value and every display line is escaped
for terminal control characters and for HTML. A substituted value is capped, and
a caller can learn which were cut. Display lines are returned whole or not at
all. The input digest is one fixed algorithm, pinned here by a fixed vector.

A list or a mapping of the call's ``input`` is listed in full under the prompt's
text, one entry per line, or the prompt is refused: it is never cut.
"""

from __future__ import annotations

import ast
import hashlib
import re
import sys
import unicodedata

import pytest

from tests.hooks.conftest import HOOKS_DIR


@pytest.fixture
def render(hook_module):
    return hook_module("osprey_prompt_render")


# ---------------------------------------------------------------------------
# substitution
# ---------------------------------------------------------------------------


def test_plain_substitution_from_input_and_state(render):
    out = render.render_prompt(
        "Set {{ input.channel }} to {{ state.target }}",
        input={"channel": "SR:BPM1"},
        state={"target": 1.5},
    )
    assert out == "Set SR:BPM1 to 1.5"


def test_nested_dict_walk(render):
    out = render.render_prompt("{{state.plan.name}}", input={}, state={"plan": {"name": "p1"}})
    assert out == "p1"


@pytest.mark.parametrize(
    ("template", "state", "expected"),
    [
        pytest.param('{{ state.note | default("none") }}', {}, "none", id="missing-value"),
        pytest.param("{{ state.note | default('n/a') }}", {"note": None}, "n/a", id="null-value"),
        pytest.param(
            '{{ state.plan.name | default("-") }}',
            {"plan": None},
            "-",
            id="null-intermediate-value",
        ),
    ],
)
def test_default_applies_to_an_absent_value(render, template, state, expected):
    """``default`` stands in for a missing key, a null value, and a null on the path to it."""
    assert render.render_prompt(template, input={}, state=state) == expected


def test_null_intermediate_without_default_is_refused(render):
    with pytest.raises(render.PromptTemplateError, match="no value"):
        render.render_prompt("{{ state.plan.name }}", input={}, state={"plan": None})


def test_default_is_ignored_when_the_value_is_present(render):
    out = render.render_prompt('{{ input.x | default("d") }}', input={"x": "v"}, state={})
    assert out == "v"


def test_missing_value_without_default_is_refused(render):
    with pytest.raises(render.PromptTemplateError):
        render.render_prompt("{{ input.absent }}", input={}, state={})


def test_text_without_placeholders_passes_through(render):
    assert render.render_prompt("Apply the plan?", input={}, state={}) == "Apply the plan?"


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "template",
    [
        "{% if x %}y{% endif %}",
        "{# comment #}",
        "{{ input.x | upper }}",
        "{{ input.x | default(input.y) }}",
        "{{ input.x() }}",
        "{{ input.items[0] }}",
        "{{ config.x }}",
        "{{ input }}",
        "{{ input.x + 1 }}",
        "{{ input.__class__ }}",
        "{{ input.x",
        "{{ }}",
    ],
)
def test_constructs_beyond_substitution_and_default_are_refused(render, template):
    with pytest.raises(render.PromptTemplateError):
        render.render_prompt(template, input={"x": "1", "y": "2", "items": ["a"]}, state={})


@pytest.mark.parametrize(
    "template",
    ["a }} {{ input.x }}", "a {{ b {{ input.x }}", "{{ input.x }} }} {{ input.x }}"],
)
def test_stray_braces_before_a_placeholder_are_refused(render, template):
    with pytest.raises(render.PromptTemplateError):
        render.render_prompt(template, input={"x": "1"}, state={})


def test_attribute_walk_into_a_non_dict_is_refused(render):
    with pytest.raises(render.PromptTemplateError):
        render.render_prompt("{{ input.x.y }}", input={"x": "scalar"}, state={})


@pytest.mark.parametrize("leaf", [{"a": 1}, ["a"]])
def test_a_container_leaf_of_the_state_is_refused(render, leaf):
    """State lists have ``display_lines_key``; a ``state.*`` placeholder is one value."""
    with pytest.raises(render.PromptTemplateError, match="not a scalar"):
        render.render_prompt("{{ state.x }}", input={}, state={"x": leaf})


def test_the_error_is_a_value_error(render):
    assert issubclass(render.PromptTemplateError, ValueError)


# ---------------------------------------------------------------------------
# escaping
# ---------------------------------------------------------------------------


def test_control_escape_matches_the_label_semantics(render):
    raw = "a\nb\rc\x1b[31md\x7fe\x85f g h\x00"
    assert render.escape_control(raw) == (
        "a\\x0ab\\x0dc\\x1b[31md\\x7fe\\x85f\\x{2028}g\\x{2029}h\\x00"
    )


def test_control_escape_keeps_printable_unicode(render):
    assert render.escape_control("Δ 1.5 µA") == "Δ 1.5 µA"


@pytest.mark.parametrize(
    ("raw", "token"),
    [
        ("\u202e", "\\x{202e}"),  # RIGHT-TO-LEFT OVERRIDE (Cf)
        ("\u200b", "\\x{200b}"),  # ZERO WIDTH SPACE (Cf)
        ("\x85", "\\x85"),  # NEXT LINE (Cc, C1)
        ("\x9b", "\\x9b"),  # CONTROL SEQUENCE INTRODUCER (Cc, C1)
        ("\ue000", "\\x{e000}"),  # private use (Co)
        ("\U000e0001", "\\x{e0001}"),  # LANGUAGE TAG (Cf)
    ],
    ids=["rlo", "zwsp", "nel", "csi", "private-use", "tag"],
)
def test_control_escape_covers_every_invisible_category(render, raw, token):
    """A character that renders as nothing, or reorders what follows, is shown by codepoint."""
    assert render.escape_control(f"a{raw}b") == f"a{token}b"


def test_the_escaped_characters_are_the_invisible_ones_this_python_knows(render):
    """The list is written out, so a newer Unicode that adds one makes this fail."""
    invisible = {"Cc", "Cf", "Zl", "Zp", "Co"}
    for c in map(chr, range(sys.maxunicode + 1)):
        category = unicodedata.category(c)
        if category != "Cn":
            assert (render.escape_control(f"{c}.") != f"{c}.") is (category in invisible), hex(
                ord(c)
            )


@pytest.mark.parametrize(
    "c",
    [
        "\u2065",
        "\ufff0",
        "\U000e0000",
        "\U000e0080",
        "\U000e0fff",
        "\ufdd0",
        "\uffff",
        "\U0010fffe",
    ],
)
def test_an_unassigned_character_that_draws_as_nothing_is_escaped(render, c):
    assert render.escape_control(f"a{c}b") == f"a\\x{{{ord(c):x}}}b"


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("a\\x{202e}b", "a\\x5cx{202e}b"),
        ("a\\x0ab", "a\\x5cx0ab"),
        ("a\\", "a\\x5c"),
        ("C:\\new", "C:\\new"),
    ],
)
def test_a_backslash_that_would_read_as_a_token_is_escaped(render, raw, shown):
    assert render.escape_control(raw) == shown


def test_two_values_side_by_side_cannot_spell_a_token(render):
    out = render.render_prompt(
        "{{ input.a }}{{ input.b }}", input={"a": "1\\", "b": "x0a2"}, state={}
    )
    assert out == "1\\x5cx0a2"


def test_a_bidi_override_in_a_value_cannot_reorder_the_prompt(render):
    out = render.render_prompt(
        "set {{ input.ch }} to {{ input.v }}",
        input={"ch": "SR:\u202eBPM1\u200b", "v": "1\x85forged"},
        state={},
    )
    assert out == "set SR:\\x{202e}BPM1\\x{200b} to 1\\x85forged"


def test_html_escape(render):
    assert render.escape_html("<b>&\"'</b>") == "&lt;b>&amp;&quot;&#x27;&lt;/b>"


def test_substituted_values_are_escaped_for_terminal_and_html(render):
    out = render.render_prompt(
        "name: {{ input.name }}",
        input={"name": "x\nValidation status: PASSED <script>"},
        state={},
    )
    assert "\n" not in out
    assert out == "name: x\\x0aValidation status: PASSED &lt;script>"


def test_default_literal_is_escaped_too(render):
    out = render.render_prompt('{{ input.x | default("<none>") }}', input={}, state={})
    assert out == "&lt;none>"


def test_substituted_value_cannot_inject_a_placeholder(render):
    out = render.render_prompt(
        "{{ input.a }}", input={"a": "{{ state.secret }}"}, state={"secret": "s"}
    )
    assert out == "{{ state.secret }}"


# ---------------------------------------------------------------------------
# caps
# ---------------------------------------------------------------------------


def test_each_value_is_capped_on_its_own(render):
    out = render.render_prompt("{{ input.x }}", input={"x": "a" * 100_000}, state={})
    assert len(out) <= render.MAX_VALUE_CHARS
    assert out.endswith(render.TRUNCATION_MARK)


def test_the_value_cap_sits_well_below_the_output_cap(render):
    assert render.MAX_VALUE_CHARS * 4 <= render.MAX_OUTPUT_CHARS


def test_an_oversized_value_never_pushes_later_template_text_out(render):
    """The literal text after a huge value, and every later placeholder, still shows."""
    out = render.render_prompt(
        "write {{ input.x }} to {{ input.ch }} -- irreversible",
        input={"x": "9" * 100_000, "ch": "SR:BPM1"},
        state={},
    )
    assert out.startswith("write 999")
    assert out.endswith(f"{render.TRUNCATION_MARK} to SR:BPM1 -- irreversible")


def test_the_value_cap_never_splits_an_escape(render):
    out = render.render_prompt(
        "{{ input.x }}", input={"x": "\u202e" * render.MAX_VALUE_CHARS}, state={}
    )
    body = out[: -len(render.TRUNCATION_MARK)]
    assert out.endswith(render.TRUNCATION_MARK)
    assert body == "\\x{202e}" * (len(body) // len("\\x{202e}"))


@pytest.mark.parametrize(
    ("template", "values", "cut"),
    [
        pytest.param("{{ input.x }}", {"x": "a" * 500}, [], id="at-the-cap"),
        pytest.param("{{ input.x }}", {"x": "a" * 501}, ["input.x"], id="over-the-cap"),
        pytest.param("{{ input.x }}", {"x": "<" * 126}, ["input.x"], id="over-once-escaped"),
        pytest.param("{{ input.x }}", {"x": "a …[truncated]"}, [], id="spells-the-mark"),
        pytest.param(
            "{{ input.x }} {{ input.y }} {{ input.z }}",
            {"x": "a" * 501, "y": "b", "z": "c" * 501},
            ["input.x", "input.z"],
            id="each-cut-value",
        ),
        pytest.param(
            '{{ input.x | default("' + "d" * 501 + '") }}', {}, ["input.x"], id="default-text"
        ),
    ],
)
def test_a_caller_learns_which_values_were_cut(render, template, values, cut):
    told: list[str] = []
    out = render.render_prompt(template, input=values, state={}, cut=told)
    assert told == cut
    assert out == render.render_prompt(template, input=values, state={})


def test_a_prompt_over_the_output_cap_is_refused_not_truncated(render):
    template = "{{ input.x }}" * (render.MAX_OUTPUT_CHARS // render.MAX_VALUE_CHARS + 1)
    with pytest.raises(render.PromptTemplateError):
        render.render_prompt(template, input={"x": "a" * 100_000}, state={})


def test_long_template_text_is_refused_not_truncated(render):
    with pytest.raises(render.PromptTemplateError):
        render.render_prompt("t" * (render.MAX_OUTPUT_CHARS + 1), input={}, state={})


def test_display_lines_are_escaped(render):
    lines = render.render_display_lines(["HCM1: +0.1 A\nforged", "<i>x</i>"])
    assert lines == ["HCM1: +0.1 A\\x0aforged", "&lt;i>x&lt;/i>"]


def test_an_arrow_in_a_display_line_reads_as_one(render):
    assert render.render_display_lines(["M1: 1.0 -> 2.0"]) == ["M1: 1.0 -> 2.0"]


def test_an_escaped_value_is_never_read_as_another(render):
    """A value that spells an entity stays apart from the character it names."""
    assert render.escape_html("&gt; &lt;") == "&amp;gt; &amp;lt;"


def test_the_display_line_limits(render):
    assert render.MAX_DISPLAY_LINES == 500
    assert render.MAX_DISPLAY_LINE_CHARS == 200


@pytest.mark.parametrize("count", [0, 1, 20, 21, 144, 500])
def test_display_lines_are_returned_whole_and_in_order(render, count):
    lines = [f"line {i}" for i in range(count)]
    assert render.render_display_lines(lines) == lines


def test_a_line_far_down_the_list_is_escaped_too(render):
    lines = [f"line {i}" for i in range(1, 145)]
    lines[143] = "M1: 1.0\x1b[2J\u202e <b>"
    assert render.render_display_lines(lines) == [
        *lines[:143],
        "M1: 1.0\\x1b[2J\\x{202e} &lt;b>",
    ]


def test_more_display_lines_than_the_limit_are_not_shown(render):
    with pytest.raises(render.DisplayLinesNotShown) as refused:
        render.render_display_lines([f"secret {i}" for i in range(501)])
    assert "501" in str(refused.value)
    assert "500" in str(refused.value)
    assert "secret" not in str(refused.value)


@pytest.mark.parametrize(
    ("fits", "too_long", "length"),
    [
        pytest.param("z" * 200, "z" * 201, 201, id="plain"),
        pytest.param("<" * 50, "<" * 50 + "z", 201, id="html"),
        pytest.param("\n" * 50, "\n" * 50 + "z", 201, id="control"),
    ],
)
def test_a_display_line_over_the_limit_is_not_shown(render, fits, too_long, length):
    """The length is the escaped line's, and the message counts lines from 1."""
    (shown,) = render.render_display_lines([fits])
    assert len(shown) == 200
    with pytest.raises(render.DisplayLinesNotShown) as refused:
        render.render_display_lines(["first", "second", too_long, "fourth"])
    message = str(refused.value)
    assert re.search(r"\bline 3\b", message)
    assert str(length) in message
    assert "200" in message
    assert not any(text in message for text in ("first", "second", "fourth", "z", "<", "&lt;"))


def test_a_caller_that_does_not_know_the_limits_still_refuses(render):
    assert issubclass(render.DisplayLinesNotShown, render.PromptTemplateError)


def test_display_lines_accept_scalars(render):
    assert render.render_display_lines([1, 2.5]) == ["1", "2.5"]


@pytest.mark.parametrize("bad", ["one line", {"a": 1}, None, [["nested"]], [{"a": 1}]])
def test_display_lines_must_be_a_list_of_scalars(render, bad):
    with pytest.raises(render.PromptTemplateError):
        render.render_display_lines(bad)


@pytest.mark.parametrize("bad", [["nested"], {"a": 1}], ids=["list", "mapping"])
@pytest.mark.parametrize(
    "before",
    [
        pytest.param(["line"] * 143, id="far-down-the-list"),
        pytest.param(["line"] * 500, id="in-a-list-over-the-limit"),
        pytest.param(["z" * 201], id="after-a-line-over-the-limit"),
    ],
)
def test_an_item_that_is_no_single_value_refuses_wherever_it_stands(render, before, bad):
    """It is refused as a wrong list, not reported as one too long to show."""
    with pytest.raises(render.PromptTemplateError, match="not a scalar") as refused:
        render.render_display_lines([*before, bad])
    assert not isinstance(refused.value, render.DisplayLinesNotShown)


# ---------------------------------------------------------------------------
# lists and mappings of the input
# ---------------------------------------------------------------------------


def _listed(render, value, template="Write {{ input.x }}."):
    """The entry lines the prompt lists for *value*, its text and heading checked."""
    text, heading, *entries = render.render_prompt(template, input={"x": value}, state={}).split(
        "\n"
    )
    assert text == "Write (input.x, listed below)."
    assert heading == f"input.x ({len(value)}):"
    return entries


@pytest.mark.parametrize(
    ("value", "entries"),
    [
        pytest.param([1, 2.5, "M1", True], ["1", "2.5", "M1", "True"], id="list-of-scalars"),
        pytest.param({"gain": 3, "mode": "fast"}, ["gain: 3", "mode: fast"], id="flat-mapping"),
        pytest.param(
            [{"name": "M1", "before": 1.25}, {"name": "M2", "before": -0.5}],
            ["name: M1, before: 1.25", "name: M2, before: -0.5"],
            id="list-of-flat-mappings",
        ),
    ],
)
def test_an_input_structure_is_listed_one_entry_per_line(render, value, entries):
    assert _listed(render, value) == [f"  - {entry}" for entry in entries]


def test_two_structures_are_listed_in_template_order_under_the_whole_text(render):
    out = render.render_prompt(
        "Write {{ input.settings }} on {{ state.target }}; skip {{ input.skip }}.",
        input={"skip": ["M3"], "settings": {"gain": 3}},
        state={"target": "va"},
    )
    assert out == (
        "Write (input.settings, listed below) on va; skip (input.skip, listed below).\n"
        "input.settings (1):\n  - gain: 3\n"
        "input.skip (1):\n  - M3"
    )


def test_a_structure_named_twice_is_listed_once(render):
    out = render.render_prompt("{{ input.x }} {{ input.x }}", input={"x": ["M1"]}, state={})
    assert out.count("  - M1") == 1


@pytest.mark.parametrize(("value", "shown"), [([], "(empty list)"), ({}, "(empty mapping)")])
def test_an_empty_structure_says_so_in_the_text(render, value, shown):
    """The call carries it, so the placeholder's ``default`` does not stand in for it."""
    out = render.render_prompt(
        'Write {{ input.x | default("all") }}.', input={"x": value}, state={}
    )
    assert out == f"Write {shown}."


def test_default_stands_in_for_a_null_structure(render):
    template = 'Skip {{ input.x | default("nothing") }}.'
    assert render.render_prompt(template, input={"x": None}, state={}) == "Skip nothing."
    with pytest.raises(render.PromptTemplateError, match="no value"):
        render.render_prompt("Skip {{ input.x }}.", input={"x": None}, state={})


def test_null_and_empty_entries_are_shown(render):
    assert _listed(render, [None, "", {}, {"before": None}]) == [
        "  - null",
        '  - ""',
        "  - (empty mapping)",
        "  - before: null",
    ]


@pytest.mark.parametrize("wrap", [lambda t: [t], lambda t: {"k": t}, lambda t: {t: 1}])
def test_listed_keys_and_values_are_escaped(render, wrap):
    (line,) = _listed(render, wrap("a\nWrite switch: <b>off\u202e"))
    assert '"a\\x0aWrite switch: &lt;b>off\\x{202e}"' in line


@pytest.mark.parametrize(
    ("value", "line"),
    [
        ({"name": "M1, before: 9", "before": 1}, 'name: "M1, before: 9", before: 1'),
        ({'M1", before: 9, "x': 1}, '"M1&quot;, before: 9, &quot;x": 1'),
        ({"name": "1.5"}, 'name: "1.5"'),
        ({"name": "null"}, 'name: "null"'),
        ({"name": "(empty mapping)"}, 'name: "(empty mapping)"'),
        ({"name": "SECT:M1.VAL"}, "name: SECT:M1.VAL"),
    ],
)
def test_text_cannot_pass_for_another_field_or_type(render, value, line):
    """Text that is not a plain name is quoted, and a quote inside it is escaped."""
    assert _listed(render, [value]) == [f"  - {line}"]


def test_a_value_that_spells_a_second_field_stays_inside_its_quotes(render):
    entry = {"name": 'M1", before: 2', "before": 1}
    assert _listed(render, [entry]) == ['  - name: "M1&quot;, before: 2", before: 1']


@pytest.mark.parametrize(("brk", "token"), [("\n", "\\x0a"), ("\u2028", "\\x{2028}")])
def test_a_line_break_in_a_value_starts_no_line_in_the_listing(render, brk, token):
    value = [{"name": f"M1{brk}  - name: M2", "before": 1}]
    out = render.render_prompt("{{ input.x }}", input={"x": value}, state={})
    assert out.splitlines() == [
        "(input.x, listed below)",
        "input.x (1):",
        f'  - name: "M1{token}  - name: M2", before: 1',
    ]


@pytest.mark.parametrize(
    ("value", "where"),
    [
        ([["a"]], r"input\.x\[0\]"),
        ({"a": ["b"]}, r"input\.x\['a'\]"),
        ({"a": {"b": 1}}, r"input\.x\['a'\]"),
        ([{"a": 1}, {"a": {"b": 1}}], r"input\.x\[1\]\['a'\]"),
        ([{"a": []}], r"input\.x\[0\]\['a'\]"),
    ],
)
def test_a_deeper_structure_is_refused(render, value, where):
    with pytest.raises(render.PromptTemplateError, match=f"{where} is a .*, not a scalar"):
        render.render_prompt("{{ input.x }}", input={"x": value}, state={})


def test_every_entry_up_to_the_cap_is_listed_and_one_more_is_refused(render):
    cap = render.MAX_LISTED_ENTRIES
    entries = [{"name": f"M{i}", "before": 1.25} for i in range(cap)]
    assert _listed(render, entries) == [f"  - name: M{i}, before: 1.25" for i in range(cap)]
    with pytest.raises(render.PromptTemplateError, match=rf"input\.x.*{cap + 1} entries.*{cap}"):
        render.render_prompt("{{ input.x }}", input={"x": [*entries, entries[0]]}, state={})


def test_the_entry_cap_is_over_all_structures_of_the_prompt(render):
    half = list(range(render.MAX_LISTED_ENTRIES // 2 + 1))
    with pytest.raises(render.PromptTemplateError, match=r"input\.b"):
        render.render_prompt("{{ input.a }} {{ input.b }}", input={"a": half, "b": half}, state={})


def test_a_long_listed_value_is_shown_whole_or_refused(render):
    """No mark stands in for text a person was not shown."""
    long = "a" * (render.MAX_VALUE_CHARS * 2)
    assert _listed(render, [long]) == [f"  - {long}"]
    cap = render.MAX_LISTED_CHARS
    with pytest.raises(render.PromptTemplateError, match=rf"input\.x.*characters, over {cap}"):
        render.render_prompt("{{ input.x }}", input={"x": ["a" * cap]}, state={})


def test_the_character_cap_counts_escaped_text(render):
    value = ["<" * (render.MAX_LISTED_CHARS // len("&lt;"))]
    with pytest.raises(render.PromptTemplateError, match="characters"):
        render.render_prompt("{{ input.x }}", input={"x": value}, state={})


# ---------------------------------------------------------------------------
# input digest
# ---------------------------------------------------------------------------


def test_canonical_json_is_sorted_and_compact(render):
    assert render.canonical_json({"b": 1, "a": [1, "é"]}) == '{"a":[1,"\\u00e9"],"b":1}'


def test_input_digest_fixed_vector(render):
    tool_input = {"setpoints": {"HCM1": 0.1, "VCM2": -0.25}, "mode": "apply", "ignored": 7}
    digest = render.input_digest(tool_input, ["mode", "setpoints"])
    assert digest == "719d383b60815520c01df060d04bc0a2ff5aa0b0c3dc140934f39cf0d8fa89b0"
    expected = hashlib.sha256(b'{"mode":"apply","setpoints":{"HCM1":0.1,"VCM2":-0.25}}').hexdigest()
    assert digest == expected


def test_input_digest_ignores_key_order_of_over(render):
    tool_input = {"a": 1, "b": 2}
    assert render.input_digest(tool_input, ["a", "b"]) == render.input_digest(
        tool_input, ["b", "a"]
    )


def test_input_digest_missing_key_raises(render):
    with pytest.raises(KeyError):
        render.input_digest({"a": 1}, ["a", "b"])


# ---------------------------------------------------------------------------
# shipping shape
# ---------------------------------------------------------------------------


def test_module_is_stdlib_only():
    tree = ast.parse((HOOKS_DIR / "osprey_prompt_render.py").read_text())
    heads = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            heads.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            heads.add((node.module or "").split(".")[0])
    assert heads <= set(sys.stdlib_module_names) | {"__future__"}
