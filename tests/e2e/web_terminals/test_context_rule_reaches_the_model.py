"""Smoke check: does the seeded web-terminal context reach the model?

The seed writes each user's context (``base.md`` + ``extra.md``) as a project
rule, :data:`osprey.deployment.web_terminals.seeding.CONTEXT_RULE_RELPATH`, in the
project the agent runs in. Asked the way the CLI is launched — the launcher's own
flags, ``--setting-sources project`` — the rule must be in the request the CLI
sends, while a ``CLAUDE.md`` under ``$CLAUDE_CONFIG_DIR`` (user scope, where the
text used to be seeded) must not be.

Model-free: ``ANTHROPIC_BASE_URL`` points at a local server that records each
request body and answers with an error, so no provider is contacted and no
credential is needed. The system prompt the CLI assembled is in that body.
"""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from osprey.agent_runner.launcher import build_claude_launch_argv
from osprey.deployment.web_terminals.seeding import CONTEXT_RULE_RELPATH
from tests.e2e.sdk_helpers import is_claude_code_available

pytestmark = [pytest.mark.e2e_smoke, pytest.mark.model_free]

_RULE_MARKER = "OSPREY-CONTEXT-RULE-PROBE"
_USER_MARKER = "OSPREY-USER-SCOPE-PROBE"


@pytest.fixture
def recorded_requests() -> Iterator[tuple[str, list[str]]]:
    """A local stand-in for the provider: records request bodies, refuses them."""
    bodies: list[str] = []

    class _Recorder(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", 0))
            bodies.append(self.rfile.read(length).decode("utf-8", "replace"))
            payload = b'{"type":"error","error":{"type":"invalid_request_error","message":"probe"}}'
            self.send_response(400)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", bodies
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not is_claude_code_available(), reason="claude CLI not available")
def test_the_context_rule_reaches_the_model_and_the_user_scope_does_not(
    tmp_path: Path, recorded_requests: tuple[str, list[str]]
) -> None:
    base_url, bodies = recorded_requests
    project_dir = tmp_path / "project"
    rule = project_dir / CONTEXT_RULE_RELPATH
    rule.parent.mkdir(parents=True)
    rule.write_text(f"# Web Terminal Context\n\n{_RULE_MARKER}\n", encoding="utf-8")
    # The launch flags load only the rendered .mcp.json, as a built project has.
    (project_dir / ".mcp.json").write_text(json.dumps({"mcpServers": {}}), encoding="utf-8")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "CLAUDE.md").write_text(f"{_USER_MARKER}\n", encoding="utf-8")

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ANTHROPIC_", "CLAUDE_CODE_")) and key != "CLAUDECODE"
    }
    env.update(
        ANTHROPIC_BASE_URL=base_url,
        ANTHROPIC_API_KEY="sk-ant-osprey-smoke-bogus",
        CLAUDE_CONFIG_DIR=str(config_dir),
    )
    argv = ["claude", *build_claude_launch_argv({})[1:], "--print", "probe"]
    subprocess.run(  # fixed argv, no shell
        argv, cwd=project_dir, env=env, capture_output=True, timeout=180, check=False
    )

    sent = "\n".join(bodies)
    assert bodies, "the CLI sent no request to the recording server"
    assert _RULE_MARKER in sent, "the project rule is not in what the CLI sent"
    assert _USER_MARKER not in sent, "a user-scope CLAUDE.md reached a project-only launch"
