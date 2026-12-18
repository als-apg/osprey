"""Inbound Slack text normalization and the ``sl_*`` entry-key contract."""

from __future__ import annotations

import pytest

from osprey.bridges.core import RESERVED_ENTRY_KEYS
from osprey.bridges.slack import events
from osprey.bridges.slack.events import normalize_text

BOT = "UBOT123"
NAMES = {"UALICE1": "Alice", "WBOB22": "Bob"}


def norm(text, names=NAMES, bot=BOT):
    return normalize_text(text, bot, names)


# --- the bot's own mention -------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            "<@UBOT123> what is the beam current?",
            "what is the beam current?",
            id="bot_mention_removed_and_ends_stripped",
        ),
        pytest.param("<@UBOT123|osprey> status?", "status?", id="bot_mention_with_label_removed"),
        pytest.param("status? <@UBOT123>", "status?", id="bot_mention_trailing_removed"),
        pytest.param("  <@UBOT123>  ", "", id="only_bot_mention_yields_empty"),
    ],
)
def test_bot_mention(raw, expected):
    assert norm(raw) == expected


def test_empty_bot_id_removes_nothing():
    assert norm("<@UBOT123> hi", bot="") == "@UBOT123 hi"


# --- other users' mentions -------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            "<@UBOT123> ask <@UALICE1> about it", "ask Alice about it", id="other_user_known_name"
        ),
        pytest.param("ping <@WBOB22>", "ping Bob", id="other_user_w_prefix_known_name"),
        pytest.param(
            "ask <@UCAROL9> now", "ask @UCAROL9 now", id="other_user_unknown_falls_back_to_id"
        ),
        pytest.param(
            "ask <@UALICE1|alice.s> now",
            "ask Alice now",
            id="other_user_with_label_uses_known_name",
        ),
        pytest.param(
            "ask <@UCAROL9|carol> now",
            "ask @UCAROL9 now",
            id="other_user_unknown_with_label_falls_back_to_id",
        ),
    ],
)
def test_other_user_mention(raw, expected):
    assert norm(raw) == expected


def test_blank_name_falls_back_to_id():
    assert norm("ask <@UALICE1>", names={"UALICE1": "  "}) == "ask @UALICE1"


def test_names_none_or_garbage_is_tolerated():
    assert normalize_text("hi <@UALICE1>", BOT, None) == "hi @UALICE1"  # type: ignore[arg-type]
    assert normalize_text("hi <@UALICE1>", BOT, ["x"]) == "hi @UALICE1"  # type: ignore[arg-type]
    assert normalize_text("hi <@UALICE1>", BOT, {"UALICE1": 5}) == "hi @UALICE1"  # type: ignore[dict-item]


# --- links -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            "see <https://example.org/x|the docs>",
            "see the docs (https://example.org/x)",
            id="labelled_link",
        ),
        pytest.param("see <https://example.org/x>", "see https://example.org/x", id="bare_link"),
        pytest.param(
            "<https://a.b/?x=1&amp;y=2>",
            "https://a.b/?x=1&y=2",
            id="link_with_escaped_query_is_unescaped",
        ),
        pytest.param("<mailto:a@b.org|a@b.org>", "a@b.org (mailto:a@b.org)", id="mailto_link"),
    ],
)
def test_link(raw, expected):
    assert norm(raw) == expected


# --- channels and broadcasts ----------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("post in <#C0123ABC|ops-room>", "post in #ops-room", id="channel_reference"),
        pytest.param(
            "post in <#C0123ABC>", "post in #C0123ABC", id="channel_reference_without_name"
        ),
    ],
)
def test_channel_reference(raw, expected):
    assert norm(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<!here> beam down", "@here beam down"),
        ("<!channel> beam down", "@channel beam down"),
        ("<!everyone> beam down", "@everyone beam down"),
        ("<!here|here> beam down", "@here beam down"),
        ("<!subteam^S0123|@operators> help", "@operators help"),
        ("<!subteam^S0123> help", "@S0123 help"),
    ],
)
def test_broadcast_tokens(raw, expected):
    assert norm(raw) == expected


# --- escaping and whitespace ----------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("a &lt; b &amp;&amp; c &gt; d", "a < b && c > d", id="entities_unescaped"),
        pytest.param(
            "literal &amp;lt; here", "literal &lt; here", id="double_escaped_entity_unescapes_once"
        ),
        pytest.param("<https://x.y|R&amp;D>", "R&D (https://x.y)", id="label_entities_unescaped"),
        pytest.param(
            "<@UBOT123>\n```\nfor i in x:\n    print(i)\n```\n  done",
            "```\nfor i in x:\n    print(i)\n```\n  done",
            id="inner_whitespace_and_code_survive",
        ),
        pytest.param("  just text  ", "just text", id="plain_text_untouched"),
    ],
)
def test_escaping_and_whitespace(raw, expected):
    assert norm(raw) == expected


def test_display_name_not_unescaped():
    assert norm("hi <@UALICE1>", names={"UALICE1": "A&amp;B"}) == "hi A&amp;B"


# --- never raises ----------------------------------------------------------


@pytest.mark.parametrize("bad", [None, 42, b"<@UBOT123> hi", ["x"], {"a": 1}])
def test_non_string_text_yields_empty(bad):
    assert normalize_text(bad, BOT, NAMES) == ""  # type: ignore[arg-type]


def test_non_string_bot_id_tolerated():
    assert normalize_text("<@UBOT123> hi", None, NAMES) == "@UBOT123 hi"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "weird",
    ["<>", "<@>", "<#>", "<!>", "<|>", "< unclosed", "closed >", "<<@UBOT123>>", "<@UBOT123|>"],
)
def test_malformed_tokens_do_not_raise(weird):
    assert isinstance(norm(weird), str)


# --- entry-key constants ---------------------------------------------------

SL_KEYS = {
    "SL_CHANNEL": "sl_channel",
    "SL_TS": "sl_ts",
    "SL_THREAD_TS": "sl_thread_ts",
    "SL_CHANNEL_TYPE": "sl_channel_type",
    "SL_TEAM": "sl_team",
    "SL_FILES": "sl_files",
    "SL_TEXT_HEAD": "sl_text_head",
    "SL_PARENT_FILES": "sl_parent_files",
}


def test_key_constants_match_contract():
    for name, value in SL_KEYS.items():
        assert getattr(events, name) == value


def test_key_constants_prefixed_unique_and_disjoint_from_reserved():
    values = list(SL_KEYS.values())
    assert all(v.startswith("sl_") for v in values)
    assert len(set(values)) == len(values)
    assert not set(values) & RESERVED_ENTRY_KEYS
