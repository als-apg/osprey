"""Shared fixtures for hook tests.

Provides a hook runner that executes hook scripts as subprocesses (matching
how Claude Code invokes them), plus config file factories.

Hook subprocesses run with a *curated* environment rather than a copy of
``os.environ``: only the interpreter/OS essentials and the switches the hooks
themselves read are forwarded, so a hook run cannot pick up ``OSPREY_CONFIG``,
``CONFIG_FILE`` or similar state leaked into the process environment by a test
that ran earlier in the same worker.

They also run against a throwaway deployment repo rather than this checkout —
see :func:`_hook_project_dir`. A hook resolves its own root with the standard
library in its own process, so the seams in ``tests/conftest.py`` cannot reach
it, and a run left to the last rung of that ladder files real records into
``<repo>/var/spool``. The suite's own spool zone reaches a hook subprocess the
way a deployment's reaches a real one: ``OSPREY_SPOOL_DIR`` is forwarded, so
:func:`hook_audit_records` finds a hook's audit entries under the test's
``tmp_path``.

Unit tests that need a hook's *helpers* rather than its end-to-end behaviour
import the module in-process through :func:`import_hook`, which contains the
first of the two side effects that come with doing so: the ``sys.path`` entry
most hooks insert for their own directory, stripped again on the way out. The
second — ``osprey_hook_log``'s process-wide config memos — outlives any single
import, so an autouse fixture blanks it around every test instead.
"""

import importlib
import json
import os
import subprocess
import sys
import time
from itertools import count
from pathlib import Path

import pytest
import yaml

from osprey_connectors.workspace import DEFAULT_AGENT_DATA_BASE_DIR

HOOKS_DIR = (
    Path(__file__).parents[2] / "src" / "osprey" / "templates" / "claude_code" / "claude" / "hooks"
)

# Interpreter and OS essentials the subprocess needs to start at all.
_SYSTEM_VARS = (
    "PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONHASHSEED",
    "HOME",
    "USERPROFILE",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "VIRTUAL_ENV",
    # Subprocess coverage. pytest-cov 7 dropped its own subprocess measurement;
    # coverage.py's ``patch = ["subprocess"]`` now sets COVERAGE_PROCESS_CONFIG,
    # which the site-packages .pth bootstrap reads to start coverage in the child.
    # COVERAGE_PROCESS_START is the older switch for driving subprocess coverage
    # manually. COVERAGE_CORE names the measurement core, so forwarding it keeps
    # the child measuring with the same tracer as the parent.
    "COVERAGE_PROCESS_CONFIG",
    "COVERAGE_PROCESS_START",
    "COVERAGE_CORE",
)

# Hook behaviour switches. Tests that need one set it with ``monkeypatch.setenv``
# (reverted at teardown), so forwarding them cannot leak across tests. Config
# location vars are deliberately absent: they are set only from an explicit
# ``config_path`` argument, never inherited.
_HOOK_VARS = (
    "CLAUDE_PROJECT_DIR",
    "CLAUDE_CONFIG_DIR",
    "OSPREY_HOOK_CONFIG",
    "OSPREY_HOOK_DEBUG",
    "OSPREY_DISPATCH_RUN",
    # Session posture. Forwarded so a test can put a hook subprocess in the
    # sandbox posture with ``monkeypatch.setenv``; without it here the curated
    # environment drops the variable and a posture test passes for the wrong
    # reason. Blanked by default in :func:`_no_session_posture` so the value
    # can only ever arrive from the test that asked for it.
    "OSPREY_EXECUTION_MODE",
    # The two anchors ``OSPREY_POSTURE_SESSION`` and ``OSPREY_AGENT_DATA_ROOT``,
    # always stamped as a pair by the web server. Forwarded for the same reason
    # and blanked in the same fixture: a developer running the suite from inside
    # a web-terminal session would otherwise hand every hook subprocess a session
    # id and an agent-data root no test asked for.
    "OSPREY_POSTURE_SESSION",
    "OSPREY_AGENT_DATA_ROOT",
    # The acting identity, which names the directory below the agent-data root
    # that the record, the reports and the approval stamps share. Forwarded so
    # a test can pin ONE identity for both halves of a subprocess run: without
    # it the parent resolves the identity from its own account and the child
    # from the curated environment, and in an image whose uid has no passwd
    # entry those are two different names — so the child writes into, or reads,
    # a directory the parent never looks at, and an absent file is the only
    # symptom. ``OSPREY_TERMINAL_USER`` is deliberately absent: it is the rung
    # ABOVE this one, so forwarding it would let a suite run from inside a
    # multi-user web terminal outrank the pin the test asked for.
    "OSPREY_AUDIT_IDENTITY",
    # The write verdict's owner ladder: the stamped owner of a dispatch job's
    # work, and the read-only bind of every login's control-context directory
    # that a shared container carries. Forwarded so a test can put a hook
    # subprocess in either position with ``monkeypatch.setenv``; without them
    # here the child would fall through to the acting identity and read the
    # host record, and a refusal test would pass for the wrong reason. Blanked
    # by default in :func:`_no_session_posture`.
    "OSPREY_CONTROL_OWNER",
    "OSPREY_CONTROL_CONTEXT_TREE",
    "OSPREY_WEB_PORT",
    # The bearer an application tool's approval prompt reads the panel's state with.
    "OSPREY_PANEL_TOKEN",
    "OSPREY_WEB_UX",
    "BLUESKY_BRIDGE_URL",
    # The record: the acting identity's own spool directory, which every
    # launcher names and every hook inherits, and the record off switch. The
    # suite-wide spool zone sets the first per test, so forwarding it is what
    # keeps a hook's audit entries in the test's own spool rather than the
    # throwaway repo's ``var/spool``.
    "OSPREY_SPOOL_DIR",
    "OSPREY_AGENT_RECORD_OFF",
)

_hook_config_seq = count()

# The hooks ship as data inside the templates tree, but that tree is reachable
# as a namespace package, so a hook can be imported by dotted path without
# putting its directory on ``sys.path`` at import time.
_HOOK_PACKAGE = "osprey.templates.claude_code.claude.hooks"

#: Hooks whose module body only defines things (the work sits behind a
#: ``__main__`` guard), so importing one in-process is inert.
_SEAM_IMPORTABLE_HOOKS = frozenset(
    {
        "osprey_approval",
        "osprey_code_review",
        "osprey_config_drift",
        "osprey_error_guidance",
        "osprey_focus_validate",
        "osprey_hook_log",
        "osprey_limits",
        "osprey_memory_guard",
        "osprey_notebook_update",
        "osprey_panels_context",
        "osprey_plan_mode",
        "osprey_prompt_render",
        "osprey_safety_file",
        "osprey_workspace_delta",
        "osprey_writes_check",
    }
)

#: Hooks that must never be imported in-process, and why.
_UNIMPORTABLE_HOOKS = {
    "osprey_cf_feedback_capture": (
        "its module body runs the hook end to end and finishes with a "
        "module-level sys.exit(0), which would tear down the importing test"
    ),
}


def import_hook(name):
    """Import a hook module in-process and hand back the module object.

    For tests that exercise a hook's helper functions directly; anything that
    depends on hook *behaviour* should go through :func:`hook_runner` instead,
    which runs the script the way Claude Code does.

    ``name`` is the module name, with or without the ``.py`` suffix. Only the
    hooks in :data:`_SEAM_IMPORTABLE_HOOKS` may be imported; asking for one that
    is not on the list raises :class:`ValueError` rather than executing it.

    The import happens here rather than at module scope for two reasons. Most
    hooks prepend their own directory to ``sys.path`` so they can import
    ``osprey_hook_log`` as a sibling — that entry is removed again on the way
    out, since leaving it there lets any later ``import osprey_hook_log``
    anywhere in the worker resolve to the template copy. The strip is
    unconditional, so it is simply a no-op for the few that never add it. And
    the audit in ``tests/infrastructure/test_import_time_audit.py`` forbids
    exactly this kind of import-time mutation in a test module, which is the
    same rule stated as a test.

    The module is cached by :mod:`importlib` for the life of the worker, so every
    call hands back the *same* object and anything written onto it outlives the
    test that wrote it. Mutate a hook module only through ``monkeypatch.setattr``,
    which puts the original back at teardown. The sole state restored for you is
    ``osprey_hook_log``'s three config memos, blanked around every test by the
    :func:`_reset_hook_log_config_caches` autouse fixture.

    ``import_hook("osprey_hook_log")`` carries one trap. It returns the copy under
    :data:`_HOOK_PACKAGE`, which is *not* the top-level ``osprey_hook_log`` that a
    hook binds when its own ``sys.path`` shim imports the sibling. Those are two
    module objects with two sets of globals, so patching the one returned here
    does not change what a hook sees. Exercise logging behaviour that has to cross
    that boundary through :func:`hook_runner`.
    """
    module_name = name[:-3] if name.endswith(".py") else name
    if module_name in _UNIMPORTABLE_HOOKS:
        raise ValueError(
            f"{module_name} cannot be imported in-process: "
            f"{_UNIMPORTABLE_HOOKS[module_name]}. Run it with the hook_runner "
            f"fixture instead."
        )
    if module_name not in _SEAM_IMPORTABLE_HOOKS:
        raise ValueError(
            f"Unknown hook {name!r}. Seam-importable hooks: "
            f"{', '.join(sorted(_SEAM_IMPORTABLE_HOOKS))}."
        )
    try:
        return importlib.import_module(f"{_HOOK_PACKAGE}.{module_name}")
    finally:
        hooks_dir = os.path.abspath(str(HOOKS_DIR))
        sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry) != hooks_dir]


def ask_reason(result):
    """The reason an approval prompt shows, asserting the hook asked."""
    assert result is not None
    output = result["hookSpecificOutput"]
    assert output["permissionDecision"] == "ask"
    return output["permissionDecisionReason"]


def unwrapped(reason):
    """An approval text without its layout: no mark on a row, a wrapped line in one."""
    lines, last = [], ""
    for row in reason.split("\n"):
        text = row[2:] if row.startswith(">") else row
        if text.startswith("  ") and len(f"{last} {text.split()[0]}") > 132:
            lines[-1] += f" {text.strip()}"
        else:
            lines.append(text)
        last = row
    return "\n".join(lines)


def ask_text(result):
    """What an approval prompt says, whatever rows it is laid out on."""
    return unwrapped(ask_reason(result))


def error_response(error_type, message, suggestions=None):
    """An OSPREY tool error as PostToolUse sees it.

    A CallToolResult-shaped dict: ``isError=True`` with the structured envelope
    (``common.make_error``) inside the first text content block.
    """
    return {
        "isError": True,
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "error": True,
                        "error_type": error_type,
                        "error_message": message,
                        "suggestions": suggestions or [],
                    }
                ),
            }
        ],
    }


def pending_review_items(root):
    """The items in the feedback hook's ``pending_reviews.json`` under *root*, or ``{}``.

    The store lives under the agent-data root: it is written while the agent runs,
    and a project's ``data/`` tree is build-owned while ``build/`` is re-rendered by
    every build. No config names a ``base_dir`` in these runs, so the hook resolves
    the framework default read here.
    """
    store = root / DEFAULT_AGENT_DATA_BASE_DIR / "feedback" / "pending_reviews.json"
    if not store.exists():
        return {}
    return json.loads(store.read_text()).get("items", {})


@pytest.fixture
def hook_module():
    """Give a test :func:`import_hook` without importing anything itself."""
    return import_hook


@pytest.fixture
def approval(hook_module, monkeypatch):
    """The `osprey_approval` module, imported through the test seam.

    Every test starts with the prompt's pre-flight budget unspent. The hook
    stamps its entry instant at import, which in the process that serves one
    prompt is when that prompt began; a test worker keeps the module for its
    whole life, so without this a row's budget would depend on how long the
    worker had been running and a slow suite would render trajectories
    differently from a fast one.

    The plan lanes' URLs must come from the config under test, not from a
    variable a developer happens to export, so those are cleared too.
    """
    module = hook_module("osprey_approval")
    monkeypatch.setattr(module, "_HOOK_ENTERED_AT", time.monotonic())
    for name in ("BLUESKY_BRIDGE_URL", "BLUESKY_VA_BRIDGE_URL", "BLUESKY_LIVE_BRIDGE_URL"):
        monkeypatch.delenv(name, raising=False)
    return module


@pytest.fixture
def error_guidance(hook_module):
    """The `osprey_error_guidance` module, imported through the test seam."""
    return hook_module("osprey_error_guidance")


@pytest.fixture
def reader(approval):
    """The reader module the approval hook actually bound at import time.

    Taken off the hook rather than imported here: the point is that the hook's
    own binding resolves, and a separate import could pass while the hook's
    sibling-import path was broken.
    """
    module = approval._target_state
    assert module is not None, "the approval hook did not bind osprey_target_state"
    return module


@pytest.fixture
def bridge_calls():
    """Recorder for the (base_url, path) pairs the approval hook asks the bridge for."""
    return []


@pytest.fixture
def fake_bridge(approval, bridge_calls, monkeypatch):
    """Factory replacing the hook's bridge verbs with a routing table.

    Takes ``{path: body}``; an unmapped path yields `None`, which is exactly what
    the real helper returns for a 404, an unreachable bridge or a malformed
    body — so a route left out of the table is a genuine failure case, not a
    test-harness gap. ``post=True`` answers ``_bridge_post_json`` from the same
    table. Every call is recorded with its base URL, which on a two-lane
    deployment is the only evidence of which lane a queue came from.
    """

    def _install(routes: dict[str, object], *, post=False):
        def _get(base_url, path, _timeout=3.0):
            bridge_calls.append((base_url, path))
            return routes.get(path)

        def _post(base_url, path, _body, _timeout):
            bridge_calls.append((base_url, path))
            return routes.get(path)

        monkeypatch.setattr(approval, "_bridge_get_json", _get)
        if post:
            monkeypatch.setattr(approval, "_bridge_post_json", _post)

    return _install


#: A render naming the framework servers a hook test calls, and nothing else.
#: The hooks know a framework tool only under these prefixes; a render with no
#: ``framework_prefixes`` reads none, and every gate takes its stricter branch.
FRAMEWORK_PREFIXES = ["mcp__controls__", "mcp__python__", "mcp__bluesky__"]
FRAMEWORK_HOOK_CONFIG = {
    "server_prefixes": FRAMEWORK_PREFIXES,
    "approval_prefixes": FRAMEWORK_PREFIXES,
    "framework_prefixes": FRAMEWORK_PREFIXES,
}


@pytest.fixture
def framework_render(tmp_path, monkeypatch):
    """Point an in-process hook at :data:`FRAMEWORK_HOOK_CONFIG`."""
    path = tmp_path / "hook_config_framework.json"
    path.write_text(json.dumps(FRAMEWORK_HOOK_CONFIG))
    monkeypatch.setenv("OSPREY_HOOK_CONFIG", str(path))
    _reset_hook_log_caches()
    return FRAMEWORK_HOOK_CONFIG


#: Module-level memos in ``osprey_hook_log``, all of them ``None`` when cold.
_HOOK_LOG_CACHES = ("_hook_config_cache", "_osprey_config_cache", "_debug_from_config")


def _reset_hook_log_caches():
    """Blank the config memos on every loaded copy of ``osprey_hook_log``.

    There are two: the one under the package path, and the top-level
    ``osprey_hook_log`` a hook's own ``sys.path`` shim creates. They are separate
    module objects with separate caches, and the hooks bind the top-level one.
    """
    for module_name in (f"{_HOOK_PACKAGE}.osprey_hook_log", "osprey_hook_log"):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for cache_name in _HOOK_LOG_CACHES:
            setattr(module, cache_name, None)


@pytest.fixture(autouse=True)
def _reset_hook_log_config_caches():
    """Isolate every test from ``osprey_hook_log``'s process-wide config memos.

    ``load_hook_config``, ``load_osprey_config`` and the debug switch each read
    their file once and keep the answer in a module global for the life of the
    process. Any test that imports a hook in-process therefore pins whatever
    config was visible on the first call — a later test pointing
    ``OSPREY_HOOK_CONFIG`` at its own file would silently get the earlier one,
    and a test that expects the shipped defaults would get a fixture's config.
    Subprocess hook runs are unaffected (they start cold), but they share the
    module with the in-process tests, so the reset is unconditional.
    """
    _reset_hook_log_caches()
    yield
    _reset_hook_log_caches()


@pytest.fixture
def hook_home(tmp_path_factory):
    """Throwaway ``$HOME`` for hook tests.

    Hooks resolve ``~/.claude/...`` from ``$HOME``; tests build their expected
    paths from this fixture rather than from the developer's real home.
    """
    return tmp_path_factory.mktemp("hook-home")


@pytest.fixture(autouse=True)
def _isolated_home(hook_home, monkeypatch):
    """Point ``$HOME`` at :func:`hook_home` for this test and its subprocesses.

    Leak guarded: without this, ``Path.home()`` in the test process and in the
    hook subprocess both resolve to the real home directory, which the memory
    guard hook is asked to write into. ``monkeypatch`` restores the previous
    values after the test.
    """
    monkeypatch.setenv("HOME", str(hook_home))
    monkeypatch.setenv("USERPROFILE", str(hook_home))
    # The state root Claude Code actually honours. Unset here so the default
    # ``$HOME/.claude`` path is what the tests exercise; a test that wants the
    # container layout sets it explicitly.
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    yield


@pytest.fixture(autouse=True)
def _no_session_posture(session_posture_leak_guard, monkeypatch):  # noqa: ARG001 - session_posture_leak_guard clears the session posture stamp
    """Run every hook test outside a session posture unless it asks for one.

    Five variables are blanked suite-wide by
    ``tests/conftest.py::session_posture_leak_guard`` — the three session
    anchors and the two control-context binds, the tree among them — and this
    fixture depends on it rather than restating them. It matters more here than
    anywhere else: those variables are forwarded to hook subprocesses through
    ``_HOOK_VARS``, so a developer running the suite from inside a narrowed
    web-terminal session would otherwise put every hook under a posture —
    deployment-wide or per-target — that no test asked for.

    ``OSPREY_CONTROL_OWNER`` is the one forwarded variable that guard leaves
    alone, so it is blanked here: a suite run from inside a dispatch job would
    otherwise hand every hook subprocess that job's owner.

    Tests that want one of them set it with ``monkeypatch.setenv`` in the test
    body, which runs after both fixtures.
    """
    monkeypatch.delenv("OSPREY_CONTROL_OWNER", raising=False)
    yield


@pytest.fixture(autouse=True)
def _no_cli_transcript_pointer(tmp_path, monkeypatch):
    """Keep every hook test from writing a real CLI transcript pointer.

    The turn-state hook writes ``<agent-data root>/cli-transcripts/<launch>``
    whenever ``OSPREY_TERMINAL_SESSION`` carries the host prefix and
    ``OSPREY_CLI_LAUNCH`` is set — exactly the environment of a suite run from
    an ``osprey chat`` shell. Both are deleted here, and the in-process hook's
    pointer root is aimed at this test's ``tmp_path``, so a test that sets them
    again still writes nowhere but there. Neither variable is on the
    ``_HOOK_VARS`` allowlist, so a subprocess hook run never inherits them.
    """
    import osprey.templates.claude_code.claude.hooks.osprey_turn_state as turn_state

    monkeypatch.delenv("OSPREY_TERMINAL_SESSION", raising=False)
    monkeypatch.delenv("OSPREY_CLI_LAUNCH", raising=False)
    monkeypatch.setattr(turn_state, "_pointer_root", lambda _payload=None: str(tmp_path))
    yield


@pytest.fixture
def _throwaway_repo(tmp_path_factory):
    """A deployment repo a hook run can resolve to that is not this checkout.

    Outside the test's own ``tmp_path`` on purpose: several suites assert the
    exact contents of a directory they build there, and a repo created inside it
    would be one more entry in that listing.
    """
    return tmp_path_factory.mktemp("hook-repo")


@pytest.fixture(autouse=True)
def _hook_root_never_the_checkout(_throwaway_repo, monkeypatch):
    """Anchor every hook run on a throwaway repo rather than this checkout.

    ``CLAUDE_PROJECT_DIR`` is the top rung of ``osprey_hook_log.get_project_dir``,
    not of ``get_repo_root``: the repo root asks ``locate_osprey_config`` first, taking
    ``project_root`` out of that config and then the config's own directory, and
    only walks for ``profile.yml`` and falls back to the project dir when no
    config file is there. The stamp therefore decides the answer whenever
    ``OSPREY_CONFIG`` names nothing — and when a runner is given a
    ``config_path``, :func:`_curated_env` sets ``OSPREY_CONFIG`` and that config
    decides instead, which is the case the ladder exists for. The variable is
    read from the environment at call time, so one stamp covers both ways a hook
    runs here: imported in-process through :func:`import_hook`, and spawned as a
    subprocess by :func:`hook_runner`, which forwards it on the ``_HOOK_VARS``
    allowlist.

    Stamped, not cleared — the opposite of :func:`_no_session_posture`, and for
    the opposite reason. Clearing a variable does not stop a hook writing; it
    aims the write at the last rung of that ladder, which is the process working
    directory, which is this checkout. A hook that records there files real
    audit entries into ``<repo>/var/spool`` that an operator cannot tell from
    records of things that really happened, and the repo guards in
    ``tests/conftest.py`` fail the session over it. The seams in ``tests/conftest.py`` cannot reach this: the hook resolves
    its root with the standard library alone, in its own process.

    A test that pins the variable itself outranks this, because a test body runs
    after every autouse fixture. That is how the modules asserting the ladder
    name their own repo, and how the two asserting its UNSET rungs blank it
    again.
    """
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(_throwaway_repo))


def _curated_env(config_path=None, hook_config_path=None, cwd=None, stamped_root=None):
    """Build the subprocess environment from the allowlists above."""
    env = {name: os.environ[name] for name in _SYSTEM_VARS + _HOOK_VARS if name in os.environ}
    if config_path:
        env["OSPREY_CONFIG"] = str(config_path)
        # Also set CONFIG_FILE so osprey_connectors.config picks it up.
        env["CONFIG_FILE"] = str(config_path)
    if hook_config_path is not None:
        env["OSPREY_HOOK_CONFIG"] = str(hook_config_path)
    if cwd is not None and env.get("CLAUDE_PROJECT_DIR") == str(stamped_root):
        # Three-tier precedence for the project dir, narrowest first: a value
        # the TEST set (so it differs from the stamp) always wins, because
        # ``CLAUDE_PROJECT_DIR`` outranking a different working directory is
        # itself under test; failing that, a run that names its own working
        # directory answers from there; failing both, the throwaway repo
        # :func:`_hook_root_never_the_checkout` stamped.
        env["CLAUDE_PROJECT_DIR"] = str(cwd)
    return env


def hook_audit_records(root, surface=None):
    """Every hook audit entry body in a sealed spool segment under *root*.

    A hook writes each decision as one ``audit`` line of its own sealed
    segment, in whichever spool directory it resolved, so the search is
    recursive. *surface* (``hook_approval``, ...) narrows to one hook. Bodies
    come oldest first, by the start time each segment's name carries.
    """
    import re

    def started(path):
        match = re.search(r"-([0-9]+)\.sealed$", path.name)
        return int(match[1]) if match else 0

    bodies = []
    for path in sorted(Path(root).rglob("*.sealed"), key=started):
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            line = json.loads(raw)
            body = line.get("body") or {}
            if line.get("kind") != "audit" or not str(body.get("surface", "")).startswith("hook_"):
                continue
            if surface is None or body.get("surface") == surface:
                bodies.append(body)
    return bodies


def hook_debug_records(root, hook=None):
    """Every hook debug entry body in a sealed spool segment under *root*.

    With hook debug on, ``log_hook`` writes each line as one ``debug`` entry
    whose body names ``source: "hook"``, in its own sealed segment. *hook*
    (``control_context``, ...) narrows to one hook. Bodies come oldest first,
    by the start time each segment's name carries.
    """
    import re

    def started(path):
        match = re.search(r"-([0-9]+)\.sealed$", path.name)
        return int(match[1]) if match else 0

    bodies = []
    for path in sorted(Path(root).rglob("*.sealed"), key=started):
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            line = json.loads(raw)
            body = line.get("body") or {}
            if line.get("kind") != "debug" or body.get("source") != "hook":
                continue
            if hook is None or body.get("hook") == hook:
                bodies.append(body)
    return bodies


def _write_hook_config(tmp_path, hook_config):
    """Serialise a hook_config dict into a per-test temp file."""
    path = tmp_path / f"hook_config_{next(_hook_config_seq)}.json"
    path.write_text(json.dumps(hook_config))
    return path


def _hook_project_dir(throwaway_repo, cwd=None):
    """The project directory a hook subprocess resolves its repo root from.

    A hook anchors its durable state — its spool above all — on the root
    ``osprey_hook_log.get_repo_root`` answers. With no config in play that root
    is the project dir, which is ``CLAUDE_PROJECT_DIR`` if set and otherwise the
    payload's own ``cwd`` field, and which is the process working directory when
    neither says anything. That resolver is stdlib-only and runs in another
    process, so neither the audit seam nor the project-root divert in
    ``tests/conftest.py`` can redirect it: left to the last rung it answers the
    checkout the suite is running in, and the hook files real records there.
    Pinning the leading rungs at a throwaway repo is what keeps a hook run out
    of the checkout, and it exercises the real resolver rather than replacing it.

    A test that names its own working directory keeps it — that directory is
    the repo it meant — and every other run gets the throwaway one.
    """
    project_dir = Path(cwd) if cwd else Path(throwaway_repo)
    project_dir.mkdir(parents=True, exist_ok=True)
    return project_dir


@pytest.fixture
def hook_runner(tmp_path, _throwaway_repo):
    """Factory to run hook scripts as subprocesses.

    Mirrors the real Claude Code hook execution: stdin receives JSON with
    tool_name and tool_input, stdout receives JSON output (or empty for allow).
    The argv after the script is what the render puts there, e.g. the approval
    hook's ``--budget``.
    """

    def run(
        hook_name,
        tool_name,
        tool_input,
        config_path=None,
        cwd=None,
        tool_response=None,
        hook_input_extra=None,
        hook_config=None,
        args=(),
    ):
        hook_script = HOOKS_DIR / hook_name
        project_dir = _hook_project_dir(_throwaway_repo, cwd)
        payload = {
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
        if tool_response is not None:
            payload["tool_response"] = tool_response
        if hook_input_extra:
            payload.update(hook_input_extra)
        payload.setdefault("cwd", str(project_dir))
        stdin_data = json.dumps(payload)

        hook_config_path = None
        if hook_config is not None:
            hook_config_path = _write_hook_config(tmp_path, hook_config)
        env = _curated_env(config_path, hook_config_path, cwd, _throwaway_repo)

        result = subprocess.run(
            [sys.executable, str(hook_script), *args],
            input=stdin_data,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd) if cwd else None,
            timeout=120,
        )
        assert result.returncode == 0, f"Hook failed (exit {result.returncode}): {result.stderr}"
        stdout = result.stdout.strip()
        if not stdout:
            return None  # Hook allowed (no output = pass through)
        # Find the JSON object in stdout (skip any log/warning lines)
        for line in reversed(stdout.split("\n")):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    pass
        # Try the full stdout as JSON
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            return None  # Non-JSON output = treat as pass through

    return run


@pytest.fixture
def hook_runner_raw(tmp_path, _throwaway_repo):
    """Factory to run hook scripts without asserting returncode.

    Same as hook_runner but returns a (returncode, stdout, stderr) tuple
    instead of parsing the JSON output. Used for crash resilience tests.
    """

    def run(
        hook_name,
        tool_name,
        tool_input,
        config_path=None,
        cwd=None,
        tool_response=None,
        hook_input_extra=None,
        stdin_override=None,
        hook_config=None,
    ):
        hook_script = HOOKS_DIR / hook_name
        project_dir = _hook_project_dir(_throwaway_repo, cwd)
        if stdin_override is not None:
            # A payload the hook cannot parse carries no root, so the
            # environment rung pinned below is the only one left.
            stdin_data = stdin_override
        else:
            payload = {
                "tool_name": tool_name,
                "tool_input": tool_input,
            }
            if tool_response is not None:
                payload["tool_response"] = tool_response
            if hook_input_extra:
                payload.update(hook_input_extra)
            payload.setdefault("cwd", str(project_dir))
            stdin_data = json.dumps(payload)

        hook_config_path = None
        if hook_config is not None:
            hook_config_path = _write_hook_config(tmp_path, hook_config)
        env = _curated_env(config_path, hook_config_path, cwd, _throwaway_repo)

        result = subprocess.run(
            [sys.executable, str(hook_script)],
            input=stdin_data,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd) if cwd else None,
            timeout=120,
        )
        return result.returncode, result.stdout, result.stderr

    return run


@pytest.fixture
def make_config(tmp_path):
    """Factory for creating test config.yml files from dicts."""

    def _make(config_dict):
        config_path = tmp_path / "config.yml"
        config_path.write_text(yaml.dump(config_dict))
        return config_path

    return _make
