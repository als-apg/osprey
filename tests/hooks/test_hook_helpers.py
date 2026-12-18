"""Tests for the shared write-gate helpers in ``osprey_hook_log``.

The write gates ask two separate questions and these helpers answer one each.
``is_write_tool(tool_name, write_tools)`` asks whether a tool is *covered* by
the generated ``write_tools`` list, matching an entry exactly or, when the entry
ends in ``.*``, on the prefix before it — the spelling ``settings.json``
PreToolUse matchers use for a self-gated MCP server, carried verbatim into
``hook_config.json``. ``is_write_call(tool_name, tool_input)`` asks whether
the call in hand actually writes, which only the framework's ``execute`` can
answer with "no": a ``readonly`` execution_mode — or a missing one, the
server's default — is not a write. It reads the full name against the render's
``framework_prefixes``, so an ``extends`` clone of that server keeps the
carve-out and a facility tool named ``execute`` does not. Both degrade rather
than raise on malformed input.

``write_tools()`` and ``short_tool_name(tool_name, prefixes)`` are the other
half: the list the gates read, with the fail-closed fallback applied in ONE
place, and the prefix strip that turns a full tool name into the short name a
per-tool rule is written against. Both live here because more than one hook asks
them, and two hooks answering "which tools are writes" or "what is this tool
called" differently is one of them gating a call the other waves through.
"""

import json

import pytest

import osprey.templates.claude_code.claude.hooks.osprey_hook_log as hook_log

#: The render the carve-out tests read: the python server and one clone of it.
_EXECUTE_RENDER = {
    "server_prefixes": ["mcp__python__", "mcp__pyva__", "mcp__plc__", "mcp__osprey__python__"],
    "framework_prefixes": ["mcp__python__", "mcp__pyva__", "mcp__osprey__python__"],
}


@pytest.fixture(autouse=True)
def _execute_render(tmp_path, monkeypatch):
    path = tmp_path / "hook_config_execute.json"
    path.write_text(json.dumps(_EXECUTE_RENDER))
    monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(path))
    hook_log._hook_config_cache = None


# ---------------------------------------------------------------------------
# is_write_call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool_input",
    [
        # A readonly python execution writes nothing.
        pytest.param({"execution_mode": "readonly"}, id="readonly"),
        # A missing execution_mode reads as readonly, matching the server default.
        pytest.param({"code": "print(1)"}, id="without-mode"),
    ],
)
def test_execute_read_only_is_not_a_write_call(tool_input):
    assert hook_log.is_write_call("mcp__python__execute", tool_input) is False


def test_execute_readwrite_is_a_write_call():
    """A non-readonly execution_mode is a write."""
    assert hook_log.is_write_call("mcp__python__execute", {"execution_mode": "readwrite"}) is True


def test_non_execute_tool_is_always_a_write_call():
    """Every other tool writes whenever it is called, whatever its arguments."""
    assert hook_log.is_write_call("mcp__controls__channel_write", {}) is True
    assert (
        hook_log.is_write_call("mcp__controls__channel_write", {"execution_mode": "readonly"})
        is True
    )


@pytest.mark.parametrize("tool_input", [None, "readonly", ["execution_mode"], 7])
def test_execute_with_non_mapping_input_is_not_a_write_call(tool_input):
    """A tool_input that is not a mapping is read as an empty one, so: readonly."""
    assert hook_log.is_write_call("mcp__python__execute", tool_input) is False


def test_a_cloned_python_server_keeps_the_readonly_carve_out():
    """`mcp__pyva__execute` is the same tool as `mcp__python__execute`.

    A deployment may clone the python server through `extends` to point one copy
    at a second target. Reading the carve-out off the full name would make every
    readonly execution on the clone a write, which the gates then refuse.
    """
    assert hook_log.is_write_call("mcp__pyva__execute", {"execution_mode": "readonly"}) is False
    assert hook_log.is_write_call("mcp__pyva__execute", {"execution_mode": "readwrite"}) is True


def test_a_prefix_carrying_underscores_resolves_against_the_render():
    """Server prefixes can carry `__` themselves; the render's own list decides."""
    assert (
        hook_log.is_write_call("mcp__osprey__python__execute", {"execution_mode": "readonly"})
        is False
    )


def test_a_facility_execute_writes_whatever_mode_it_names():
    """The carve-out is the framework's; a facility server's `execute` always writes."""
    assert hook_log.is_write_call("mcp__plc__execute", {"execution_mode": "readonly"}) is True


def test_a_render_naming_no_framework_server_has_no_carve_out(tmp_path, monkeypatch):
    path = tmp_path / "hook_config_bare.json"
    path.write_text(json.dumps({"server_prefixes": ["mcp__python__"]}))
    monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(path))
    hook_log._hook_config_cache = None
    assert hook_log.is_write_call("mcp__python__execute", {"execution_mode": "readonly"}) is True


# ---------------------------------------------------------------------------
# is_write_tool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool", "write_tools", "expected"),
    [
        # An entry equal to the tool name covers it.
        pytest.param(
            "mcp__controls__channel_write",
            ["mcp__controls__channel_write", "mcp__python__execute"],
            True,
            id="exact-entry-matches",
        ),
        # An exact entry covers nothing but itself.
        pytest.param(
            "mcp__controls__channel_read",
            ["mcp__controls__channel_write"],
            False,
            id="exact-entry-does-not-match-another-tool",
        ),
        # ``mcp__myserver__.*`` covers every tool on that server.
        pytest.param(
            "mcp__myserver__set_current",
            ["mcp__myserver__.*"],
            True,
            id="wildcard-entry-matches-on-prefix",
        ),
        # The prefix has to match; a neighbouring server is not covered.
        pytest.param(
            "mcp__otherserver__set_current",
            ["mcp__myserver__.*"],
            False,
            id="wildcard-entry-does-not-match-a-different-prefix",
        ),
        # ``foo.*`` covers ``foo``: the rule is startswith, and ``.*`` matches empty.
        pytest.param("foo", ["foo.*"], True, id="wildcard-entry-matches-the-bare-prefix-itself"),
    ],
)
def test_write_tool_entry_coverage(tool, write_tools, expected):
    """An exact entry covers only its own tool; a ``<prefix>.*`` entry covers tools by prefix."""
    assert hook_log.is_write_tool(tool, write_tools) is expected


def test_non_string_entries_are_ignored():
    """A malformed entry is skipped, and the valid entries still match."""
    write_tools = [None, 42, {"tool": "mcp__python__execute"}, "mcp__python__execute"]
    assert hook_log.is_write_tool("mcp__python__execute", write_tools) is True
    assert hook_log.is_write_tool("mcp__controls__channel_write", write_tools) is False


@pytest.mark.parametrize("write_tools", [[], None])
def test_empty_write_tools_covers_nothing(write_tools):
    """With no entries there is nothing to match."""
    assert hook_log.is_write_tool("mcp__python__execute", write_tools) is False


# ---------------------------------------------------------------------------
# write_tools
# ---------------------------------------------------------------------------


@pytest.fixture
def hook_config_file(tmp_path, monkeypatch):
    """Point ``load_hook_config`` at a hook_config.json this test writes."""

    def _write(payload):
        path = tmp_path / "hook_config.json"
        path.write_text(json.dumps(payload))
        monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(path))
        return path

    return _write


def test_write_tools_returns_the_generated_list(hook_config_file):
    """A rendered deployment's own matchers, including a self-gated server."""
    hook_config_file({"write_tools": ["mcp__controls__channel_write", "mcp__bluesky__.*"]})

    assert hook_log.write_tools() == ["mcp__controls__channel_write", "mcp__bluesky__.*"]


def test_write_tools_falls_back_when_the_key_is_absent(hook_config_file):
    """A hook_config with no ``write_tools`` key gets the framework floor."""
    hook_config_file({"server_prefixes": ["mcp__controls__"]})

    assert hook_log.write_tools() == hook_log.FALLBACK_WRITE_TOOLS
    assert "mcp__controls__channel_write" in hook_log.write_tools()


def test_write_tools_falls_back_when_the_file_is_missing(tmp_path, monkeypatch):
    """No hook_config at all is fail-closed, not "gate nothing"."""
    monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(tmp_path / "absent.json"))

    assert hook_log.write_tools() == hook_log.FALLBACK_WRITE_TOOLS


def test_an_explicitly_empty_list_is_taken_at_its_word(hook_config_file):
    """A generated empty list gates nothing — the renderer lint owns that case.

    ``_lint_write_tools_are_gated`` refuses to emit a render whose write tools
    reach no gate, so an empty list here is a deployment that has none rather
    than a file this could not read. Substituting the fallback would gate tools
    the deployment does not have.
    """
    hook_config_file({"write_tools": []})

    assert hook_log.write_tools() == []


# ---------------------------------------------------------------------------
# short_tool_name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tool_name", "short_name"),
    [
        # The ordinary case: a server prefix comes off and the tool name is left.
        pytest.param("mcp__controls__channel_write", "channel_write", id="matching-prefix"),
        # A tool from a server no prefix list carries is still an MCP tool name.
        pytest.param("mcp__other__do_thing", "do_thing", id="unlisted-server"),
        # A built-in tool has no server to strip.
        pytest.param("Bash", "Bash", id="no-mcp-shape"),
    ],
)
def test_short_tool_name_strips_the_server_prefix(tool_name, short_name):
    assert hook_log.short_tool_name(tool_name, ["mcp__controls__"]) == short_name


def test_the_longest_matching_prefix_wins():
    """One server prefix can be a prefix of another, and the shorter one lies.

    Stripping ``mcp__bluesky__`` off a ``mcp__bluesky_va__`` tool would leave
    ``va__queue_start``, which matches no per-tool rule anyone wrote.
    """
    prefixes = ["mcp__bluesky__", "mcp__bluesky_va__"]

    assert hook_log.short_tool_name("mcp__bluesky_va__queue_start", prefixes) == "queue_start"


@pytest.mark.parametrize("prefixes", [[], None, [None, 42]])
def test_short_tool_name_survives_a_useless_prefix_list(prefixes):
    """No usable prefixes leaves the MCP-shape fallback to answer."""
    assert hook_log.short_tool_name("mcp__controls__channel_write", prefixes) == "channel_write"
