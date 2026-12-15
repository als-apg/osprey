"""Tests for the Logbook Entry Composer API.

Covers:
  - Validation: no artifact_id provided → 422
  - Artifact not found → 404
  - Missing provider config → 503
  - Successful compose with artifact (mocked LLM)
  - Submit creates draft JSON in workspace/drafts/
  - Submit response includes ARIEL URL with draft_id
  - Submit stays silent on the web-terminal channel — see
    test_logbook_no_agent_attribution.py
  - Prompt assembly: all Purpose × Detail combinations
  - Compose with steering fields (purpose/detail_level/nudge)
  - Compose with custom_prompt
  - Compose backward compatibility (no steering fields)
  - Assemble-prompt endpoint
  - Model routing: the panel's id, refused unless served; the composition model
  - Served-models endpoint for the panel's selector
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

from osprey.agent_record.contract import Drain
from osprey.registry.web import framework_web_port_default

_MODULE = "osprey.interfaces.artifacts.logbook"


def _make_artifact(store, title="Test Plot", artifact_type="plot_html"):
    """Create a minimal artifact for testing."""
    return store.save_file(
        file_content=b"<html>test</html>",
        filename="test.html",
        artifact_type=artifact_type,
        title=title,
        description="A test artifact",
        mime_type="text/html",
        tool_source="execute",
    )


def _llm_json_response(subject="Test Subject", details="Test details.", tags=None):
    """Build a JSON string that aget_chat_completion would return."""
    if tags is None:
        tags = ["beam", "current"]
    return json.dumps(
        {
            "subject": subject,
            "details": details,
            "tags": tags,
        }
    )


# Default provider config returned by get_provider_config("cborg")
_MOCK_PROVIDER_CONFIG = {
    "api_key": "test-key",
    "base_url": "https://api.example.com/v1",
    "default_model": "claude-sonnet-5",
    "models": ["claude-opus-5", "claude-sonnet-5", "claude-haiku-4-5"],
}

# Default logbook.composition config returned by get_config_value
_MOCK_COMPOSITION_CONFIG = {
    "provider": "anthropic",
    "model": "claude-haiku-4-5",
}


def _patch_model_resolution():
    """Context manager that patches provider/config resolution for compose tests."""
    return (
        patch("osprey_connectors.config.get_config_value", return_value=_MOCK_COMPOSITION_CONFIG),
        patch("osprey.models.config.get_provider_config", return_value=_MOCK_PROVIDER_CONFIG),
    )


def _node(kind, line, ts, body, **extra):
    """A timeline node of the session, as the record's ``timeline`` read answers it."""
    node = {"kind": kind, "key": f"cc:alice:sess-logbook:{line}:0", "ts": ts, "body": body}
    node.update(extra)
    return node


@pytest.fixture
def session_record(monkeypatch):
    """The session ``sess-logbook`` and a fake record serving its timeline.

    ``dirs`` holds every project dir the current session was looked up in;
    ``serve(nodes)`` sets the timeline the record answers.
    """
    from types import SimpleNamespace

    from osprey.agent_record.client import ClientAnswer
    from osprey.mcp_server import session as session_mod
    from tests.agent_record.fakes import FakeRecordClient

    state = SimpleNamespace(client=FakeRecordClient(), dirs=[])

    def current(project_dir=None):
        state.dirs.append(project_dir)
        return "sess-logbook"

    def serve(nodes):
        state.client.answers["timeline"] = ClientAnswer(data=nodes, complete=True)

    state.serve = serve
    monkeypatch.setattr(session_mod, "current_session_id", current)
    monkeypatch.setattr(session_mod, "record_client", lambda: state.client)
    monkeypatch.delenv("OSPREY_DISPATCH_RUN", raising=False)
    return state


class TestLogbookCompose:
    """Tests for POST /api/logbook/compose."""

    def test_compose_requires_id(self, app_client):
        """422 when no artifact_id provided."""
        resp = app_client.post("/api/logbook/compose", json={})
        assert resp.status_code == 422
        assert "at least one" in resp.json()["detail"].lower()

    def test_compose_artifact_not_found(self, app_client):
        """404 for nonexistent artifact_id."""
        p1, p2 = _patch_model_resolution()
        with p1, p2:
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": "nonexistent"},
            )
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()

    def test_compose_no_provider_config(self, app_client):
        """503 with clear message when provider not found."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        with (
            patch(
                "osprey_connectors.config.get_config_value", return_value=_MOCK_COMPOSITION_CONFIG
            ),
            patch("osprey.models.config.get_provider_config", return_value={}),
        ):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )
        assert resp.status_code == 503
        assert "provider" in resp.json()["detail"].lower()

    def test_compose_success_artifact(self, app_client):
        """Mock aget_chat_completion, verify subject/details/tags returned."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store, title="Beam Current Plot")

        mock_llm = AsyncMock(
            return_value=_llm_json_response(
                subject="Beam current analysis",
                details="Observed stable beam current at 500 mA.",
                tags=["beam", "current", "analysis"],
            )
        )

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["subject"] == "Beam current analysis"
        assert data["details"] == "Observed stable beam current at 500 mA."
        assert "beam" in data["tags"]
        assert entry.id in data["artifact_ids"]

    @pytest.mark.parametrize(
        ("title", "llm_text", "subject"),
        [
            # LLM wrapping JSON in ```json fences
            pytest.param(
                "Beam Current Plot",
                '```json\n{"subject": "Beam analysis", "details": "Stable beam.", "tags": ["beam"]}\n```',
                "Beam analysis",
                id="markdown_fenced_json",
            ),
            # LLM adding conversational preamble before the JSON
            pytest.param(
                "Test Plot",
                'Here is the logbook entry:\n{"subject": "Test", "details": "Details.", "tags": ["test"]}',
                "Test",
                id="json_with_preamble",
            ),
        ],
    )
    def test_compose_reads_json_the_llm_wrapped(self, app_client, title, llm_text, subject):
        """JSON the LLM wrapped in fences or a preamble must not cause a 503."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store, title=title)

        mock_llm = AsyncMock(return_value=llm_text)

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.json()}"
        data = resp.json()
        assert data["subject"] == subject


class TestLogbookSubmit:
    """Tests for POST /api/logbook/submit."""

    def test_submit_creates_draft(self, app_client, tmp_path):
        """Draft JSON written to workspace/drafts/."""
        with patch(f"{_MODULE}.resolve_shared_data_root", return_value=tmp_path):
            resp = app_client.post(
                "/api/logbook/submit",
                json={
                    "subject": "Test entry",
                    "details": "Details here.",
                    "tags": ["test"],
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["draft_id"].startswith("draft-")

        # Verify draft file exists (exclude the -metadata.json companion)
        drafts_dir = tmp_path / "drafts"
        draft_files = [
            f for f in drafts_dir.glob("draft-*.json") if not f.name.endswith("-metadata.json")
        ]
        assert len(draft_files) == 1

        draft_data = json.loads(draft_files[0].read_text())
        assert draft_data["subject"] == "Test entry"
        assert draft_data["details"] == "Details here."
        assert draft_data["tags"] == ["test"]

    def test_submit_returns_ariel_url(self, app_client, tmp_path):
        """Response includes ARIEL URL with draft_id."""
        with patch(f"{_MODULE}.resolve_shared_data_root", return_value=tmp_path):
            resp = app_client.post(
                "/api/logbook/submit",
                json={"subject": "Test", "details": "Details."},
            )

        data = resp.json()
        assert "url" in data
        assert data["draft_id"] in data["url"]
        assert "/#create?draft=" in data["url"]

    def test_submit_url_is_browser_resolvable(self, app_client, tmp_path, monkeypatch):
        """Without ARIEL_WEB_URL, the submit URL must be a web-terminal-relative
        proxy path — not an absolute container-internal address.

        Regression: an absolute loopback address — ARIEL's own layout port
        included — is unreachable from the user's browser. The panel embeds via
        /panel/ariel and resolves the URL with ``new URL(url, origin)``, so it
        must be origin-relative to load through the proxy.
        """
        monkeypatch.delenv("ARIEL_WEB_URL", raising=False)
        with patch(f"{_MODULE}.resolve_shared_data_root", return_value=tmp_path):
            resp = app_client.post(
                "/api/logbook/submit",
                json={"subject": "Test", "details": "Details."},
            )

        url = resp.json()["url"]
        assert not url.startswith("http://127.0.0.1")
        assert str(framework_web_port_default("ariel")) not in url
        assert url.startswith("/panel/ariel")

    def test_submit_creates_metadata_json_attachment(self, app_client, tmp_path):
        """Submit creates a metadata.json file and includes it in attachment_paths."""
        with patch(f"{_MODULE}.resolve_shared_data_root", return_value=tmp_path):
            resp = app_client.post(
                "/api/logbook/submit",
                json={
                    "subject": "Test entry",
                    "details": "Details here.",
                    "tags": ["test"],
                },
            )

        assert resp.status_code == 200
        data = resp.json()
        draft_id = data["draft_id"]

        # Verify metadata.json file exists
        meta_file = tmp_path / "drafts" / f"{draft_id}-metadata.json"
        assert meta_file.exists(), "metadata.json attachment file not created"

        # Verify its content has session_metadata
        meta_content = json.loads(meta_file.read_text())
        assert "session_metadata" in meta_content

        # Verify it's listed in the draft's attachment_paths
        draft_file = tmp_path / "drafts" / f"{draft_id}.json"
        draft_data = json.loads(draft_file.read_text())
        assert any(
            path.endswith(f"{draft_id}-metadata.json") for path in draft_data["attachment_paths"]
        ), "metadata.json not in attachment_paths"

    def test_submit_reports_a_missing_browser_with_the_install_command(self, app_client, tmp_path):
        """An artifact that needs the absent browser answers 503 with the converter's sentence."""
        from osprey.mcp_server.export.converter import (
            BROWSER_MISSING_MESSAGE,
            PlaywrightNotInstalledError,
        )

        with (
            patch(f"{_MODULE}.resolve_shared_data_root", return_value=tmp_path),
            patch(
                "osprey.agent_runner.artifact_resolve.resolve_artifact_paths",
                AsyncMock(side_effect=PlaywrightNotInstalledError(BROWSER_MISSING_MESSAGE)),
            ),
        ):
            resp = app_client.post(
                "/api/logbook/submit",
                json={"subject": "Test", "details": "Details.", "artifact_ids": ["plot"]},
            )

        assert resp.status_code == 503
        assert resp.json()["detail"] == BROWSER_MISSING_MESSAGE
        drafts = [
            f
            for f in (tmp_path / "drafts").glob("draft-*.json")
            if not f.name.endswith("-metadata.json")
        ]
        assert drafts == []


class TestAssemblePrompt:
    """Tests for assemble_prompt() and POST /api/logbook/assemble-prompt."""

    @pytest.mark.parametrize(
        "purpose",
        ["observation", "action_taken", "anomaly", "investigation", "routine_check", "general"],
    )
    @pytest.mark.parametrize("detail_level", ["brief", "standard", "detailed"])
    def test_assemble_prompt_all_combos(self, purpose, detail_level):
        """Every Purpose × Detail combination produces a valid prompt."""
        from osprey.interfaces.artifacts.logbook import (
            BASE_PREAMBLE,
            DETAIL_FRAGMENTS,
            JSON_FORMAT_INSTRUCTIONS,
            PURPOSE_FRAGMENTS,
            assemble_prompt,
        )

        result = assemble_prompt(purpose=purpose, detail_level=detail_level)

        assert BASE_PREAMBLE in result
        assert PURPOSE_FRAGMENTS[purpose] in result
        assert DETAIL_FRAGMENTS[detail_level] in result
        assert JSON_FORMAT_INSTRUCTIONS in result
        # No nudge → no "Additional operator guidance" line
        assert "Additional operator guidance" not in result

    def test_assemble_prompt_with_nudge(self):
        """Nudge text appears in assembled prompt."""
        from osprey.interfaces.artifacts.logbook import assemble_prompt

        result = assemble_prompt(nudge="Focus on SR current readings")
        assert "Additional operator guidance: Focus on SR current readings" in result

    def test_assemble_prompt_empty_nudge_ignored(self):
        """Whitespace-only nudge is ignored."""
        from osprey.interfaces.artifacts.logbook import assemble_prompt

        result = assemble_prompt(nudge="   ")
        assert "Additional operator guidance" not in result

    def test_assemble_prompt_unknown_purpose_falls_back(self):
        """Unknown purpose falls back to 'general'."""
        from osprey.interfaces.artifacts.logbook import PURPOSE_FRAGMENTS, assemble_prompt

        result = assemble_prompt(purpose="nonexistent")
        assert PURPOSE_FRAGMENTS["general"] in result

    def test_assemble_prompt_unknown_detail_falls_back(self):
        """Unknown detail_level falls back to 'standard'."""
        from osprey.interfaces.artifacts.logbook import DETAIL_FRAGMENTS, assemble_prompt

        result = assemble_prompt(detail_level="nonexistent")
        assert DETAIL_FRAGMENTS["standard"] in result

    def test_assemble_endpoint(self, app_client):
        """POST /api/logbook/assemble-prompt returns assembled prompt."""
        resp = app_client.post(
            "/api/logbook/assemble-prompt",
            json={"purpose": "anomaly", "detail_level": "brief"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "prompt" in data
        assert "anomaly" in data["prompt"].lower()
        assert "1-2 sentences" in data["prompt"]

    def test_assemble_endpoint_defaults(self, app_client):
        """POST /api/logbook/assemble-prompt with empty body uses defaults."""
        resp = app_client.post("/api/logbook/assemble-prompt", json={})
        assert resp.status_code == 200
        data = resp.json()
        assert "prompt" in data
        # Default purpose=general, detail_level=standard
        assert "factual logbook entry" in data["prompt"].lower()
        assert "1 short paragraph" in data["prompt"]

    def test_assemble_endpoint_with_nudge(self, app_client):
        """POST /api/logbook/assemble-prompt includes nudge in prompt."""
        resp = app_client.post(
            "/api/logbook/assemble-prompt",
            json={"nudge": "Mention the orbit feedback status"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "Mention the orbit feedback status" in data["prompt"]


class TestComposeWithSteering:
    """Tests for compose endpoint with steering/custom_prompt fields."""

    def test_compose_backward_compat(self, app_client):
        """POST with only artifact_id (no steering) still uses legacy prompt."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        # Verify the legacy SYSTEM_PROMPT was used (contains "Write concise")
        call_args = mock_llm.call_args
        system_msg = call_args.kwargs["chat_request"].messages[0].content
        assert "Write concise" in system_msg

    def test_compose_with_steering(self, app_client):
        """POST with purpose/detail_level uses assembled prompt."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={
                    "artifact_id": entry.id,
                    "purpose": "anomaly",
                    "detail_level": "detailed",
                    "nudge": "Check BPM readings",
                },
            )

        assert resp.status_code == 200
        call_args = mock_llm.call_args
        system_msg = call_args.kwargs["chat_request"].messages[0].content
        assert "anomaly" in system_msg.lower()
        assert "2-3 paragraphs" in system_msg
        assert "Check BPM readings" in system_msg

    def test_compose_with_custom_prompt(self, app_client):
        """POST with custom_prompt uses it directly as system prompt."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())
        custom = "You are a custom prompt. Respond with JSON."

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id, "custom_prompt": custom},
            )

        assert resp.status_code == 200
        call_args = mock_llm.call_args
        system_msg = call_args.kwargs["chat_request"].messages[0].content
        assert system_msg == custom

    def test_compose_custom_prompt_overrides_steering(self, app_client):
        """custom_prompt takes precedence over purpose/detail_level."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())
        custom = "Custom override prompt."

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={
                    "artifact_id": entry.id,
                    "purpose": "anomaly",
                    "detail_level": "brief",
                    "custom_prompt": custom,
                },
            )

        assert resp.status_code == 200
        call_args = mock_llm.call_args
        system_msg = call_args.kwargs["chat_request"].messages[0].content
        assert system_msg == custom

    def test_compose_session_log_disabled(self, app_client, session_record):
        """include_session_log=False omits audit trail from user prompt."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with (
            p1,
            p2,
            patch("osprey.models.completion.aget_chat_completion", mock_llm),
        ):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id, "include_session_log": False},
            )

        assert resp.status_code == 200
        # The session is not read at all.
        assert session_record.client.calls == []

    def test_compose_multiple_artifacts(self, app_client):
        """artifact_ids sends multiple artifacts to the LLM context."""
        store = app_client.app.state.artifact_store
        e1 = _make_artifact(store, title="Plot A")
        e2 = _make_artifact(store, title="Plot B", artifact_type="csv")

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_ids": [e1.id, e2.id]},
            )

        assert resp.status_code == 200
        call_args = mock_llm.call_args
        user_msg = call_args.kwargs["chat_request"].messages[1].content
        assert "Plot A" in user_msg
        assert "Plot B" in user_msg
        data = resp.json()
        assert e1.id in data["artifact_ids"]
        assert e2.id in data["artifact_ids"]

    def test_compose_all_artifacts(self, app_client):
        """artifact_ids=["all"] loads every artifact from the store."""
        store = app_client.app.state.artifact_store
        _make_artifact(store, title="Alpha")
        _make_artifact(store, title="Beta")

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_ids": ["all"]},
            )

        assert resp.status_code == 200
        call_args = mock_llm.call_args
        user_msg = call_args.kwargs["chat_request"].messages[1].content
        assert "Alpha" in user_msg
        assert "Beta" in user_msg

    def test_compose_routes_the_panel_choice(self, app_client):
        """model= names a served id; it is sent as is."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id, "model": "claude-opus-5"},
            )

        assert resp.status_code == 200
        call_args = mock_llm.call_args
        assert call_args.kwargs["provider"] == "anthropic"
        assert call_args.kwargs["model_id"] == "claude-opus-5"

    @pytest.mark.parametrize("picked", ["gpt-6-sol", "sonnet"])
    def test_compose_refuses_an_id_the_provider_does_not_serve(self, app_client, picked):
        """A browser-sent id outside the served list is a 400 naming the list."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id, "model": picked},
            )

        assert resp.status_code == 400
        detail = resp.json()["detail"]
        assert picked in detail
        assert "claude-opus-5, claude-sonnet-5, claude-haiku-4-5" in detail
        mock_llm.assert_not_called()

    def test_compose_default_is_the_composition_model(self, app_client):
        """No model= uses logbook.composition.model."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        assert mock_llm.call_args.kwargs["model_id"] == "claude-haiku-4-5"

    def test_compose_default_falls_back_to_the_main_model(self, app_client):
        """No composition model: the deployment's main model answers."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        values = {
            "logbook.composition": {},
            "claude_code.provider": "anthropic",
            "claude_code.default_model": "claude-opus-5",
        }
        mock_llm = AsyncMock(return_value=_llm_json_response())

        with (
            patch(
                "osprey_connectors.config.get_config_value",
                side_effect=lambda path, default=None: values.get(path, default),
            ),
            patch("osprey.models.config.get_provider_config", return_value=_MOCK_PROVIDER_CONFIG),
            patch("osprey.models.completion.aget_chat_completion", mock_llm),
        ):
            resp = app_client.post("/api/logbook/compose", json={"artifact_id": entry.id})

        assert resp.status_code == 200
        assert mock_llm.call_args.kwargs["model_id"] == "claude-opus-5"


class TestLogbookModels:
    """GET /api/logbook/models fills the compose panel's selector."""

    def test_lists_the_served_models_with_display_names(self, app_client):
        p1, p2 = _patch_model_resolution()
        with p1, p2:
            resp = app_client.get("/api/logbook/models")

        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "anthropic"
        assert body["default"] == "claude-haiku-4-5"
        assert body["models"] == [
            {"id": "claude-opus-5", "name": "Opus 5"},
            {"id": "claude-sonnet-5", "name": "Sonnet 5"},
            {"id": "claude-haiku-4-5", "name": "Haiku 4.5"},
        ]

    def test_no_provider_is_a_503(self, app_client):
        with (
            patch("osprey_connectors.config.get_config_value", return_value={}),
            patch("osprey.models.config.get_provider_config", return_value={}),
        ):
            resp = app_client.get("/api/logbook/models")

        assert resp.status_code == 503


class TestUserPromptContent:
    """Verify the exact content the LLM sees in the user message.

    Each test calls ``/api/logbook/compose`` with a mocked LLM, then inspects
    ``mock_llm.call_args.kwargs["chat_request"].messages[1].content`` to
    assert on the user prompt that is actually sent.
    """

    def _get_user_prompt(self, mock_llm) -> str:
        """Extract the user message content from the mocked LLM call."""
        return mock_llm.call_args.kwargs["chat_request"].messages[1].content

    def test_prompt_includes_artifact_summary(self, app_client):
        """Artifact summary dict appears in the user prompt when populated."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store, title="Beam Data")
        entry.summary = {"mean_current": 500.2, "std": 1.3}

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        user_msg = self._get_user_prompt(mock_llm)
        assert "Summary:" in user_msg
        assert "500.2" in user_msg
        assert "mean_current" in user_msg

    def test_prompt_includes_artifact_category(self, app_client):
        """Artifact category appears in the user prompt when set."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store, title="SR Data Export")
        entry.category = "data"

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        user_msg = self._get_user_prompt(mock_llm)
        assert "Category: data" in user_msg

    def test_prompt_no_summary_when_empty(self, app_client):
        """Empty summary dict does not produce a Summary line (avoids noise)."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store, title="Simple Plot")
        assert entry.summary == {}

        mock_llm = AsyncMock(return_value=_llm_json_response())

        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        user_msg = self._get_user_prompt(mock_llm)
        assert "Summary:" not in user_msg

    def test_prompt_includes_chat_history(self, app_client, session_record):
        """Chat history between user and assistant appears in the user prompt."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())
        session_record.serve(
            [
                _node(
                    "prompt",
                    "u1",
                    "2026-02-22T10:00:00+00:00",
                    {"text": "What is the beam current?"},
                ),
                _node(
                    "answer",
                    "a1",
                    "2026-02-22T10:00:05+00:00",
                    {"text": "The beam current is 500 mA."},
                ),
            ]
        )

        p1, p2 = _patch_model_resolution()
        with (
            p1,
            p2,
            patch("osprey.models.completion.aget_chat_completion", mock_llm),
        ):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        user_msg = self._get_user_prompt(mock_llm)
        assert "## Conversation log" in user_msg
        assert "USER: What is the beam current?" in user_msg
        assert "ASSISTANT: The beam current is 500 mA." in user_msg
        (call,) = session_record.client.calls_to("timeline")
        assert call["session_id"] == "sess-logbook"
        assert call["wait"] == Drain(session_id="sess-logbook")

    def test_prompt_excludes_tool_arguments(self, app_client, session_record):
        """Audit trail entries carry tool names and results but NOT arguments.

        Arguments are the part of a session most likely to hold values the
        operator did not mean to publish (the feedback composer states and
        enforces the same policy), and the composition prompt leaves the
        deployment for an external LLM provider.
        """
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())
        session_record.serve(
            [
                _node(
                    "tool_call",
                    "c1",
                    "2026-02-22T10:00:00+00:00",
                    {
                        "id": "t1",
                        "name": "mcp__controls__channel_read",
                        "input": {"channels": ["SR:CURRENT"]},
                    },
                    result={"body": {"content": '{"status": "success", "value": 500.0}'}},
                ),
            ]
        )

        p1, p2 = _patch_model_resolution()
        with (
            p1,
            p2,
            patch("osprey.models.completion.aget_chat_completion", mock_llm),
        ):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200
        user_msg = self._get_user_prompt(mock_llm)
        assert "## Recent session activity" in user_msg
        assert "channel_read" in user_msg
        assert "500.0" in user_msg
        assert "SR:CURRENT" not in user_msg
        assert "args=" not in user_msg

    def test_prompt_says_when_the_record_is_unavailable(self, app_client, session_record):
        """A session the record could not answer is named as such, never shown as empty."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)
        session_record.client.unavailable = "connection refused"

        mock_llm = AsyncMock(return_value=_llm_json_response())
        p1, p2 = _patch_model_resolution()
        with (
            p1,
            p2,
            patch("osprey.models.completion.aget_chat_completion", mock_llm),
        ):
            resp = app_client.post("/api/logbook/compose", json={"artifact_id": entry.id})

        assert resp.status_code == 200
        user_msg = self._get_user_prompt(mock_llm)
        assert "The session record is unavailable (connection refused)" in user_msg

    def test_prompt_chat_history_excluded_when_session_log_disabled(
        self, app_client, session_record
    ):
        """include_session_log=False omits both chat history and audit trail."""
        store = app_client.app.state.artifact_store
        entry = _make_artifact(store)

        mock_llm = AsyncMock(return_value=_llm_json_response())
        session_record.serve(
            [_node("prompt", "u1", "2026-02-22T10:00:00+00:00", {"text": "hello"})]
        )

        p1, p2 = _patch_model_resolution()
        with (
            p1,
            p2,
            patch("osprey.models.completion.aget_chat_completion", mock_llm),
        ):
            resp = app_client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id, "include_session_log": False},
            )

        assert resp.status_code == 200
        user_msg = self._get_user_prompt(mock_llm)
        assert "Conversation log" not in user_msg
        assert "Recent session activity" not in user_msg
        assert session_record.client.calls == []


class TestTranscriptDirIsResolvedOnce:
    """``/compose`` reads the agent's project dir from app state, never from cwd.

    The bug this guards: the route resolved the transcript directory with
    ``Path.cwd()`` on every request. That happens to be right for the in-process
    chat companion, whose cwd IS the agent's Claude project dir, and wrong for
    the standalone ``osprey artifacts`` gallery, which is a uvicorn factory
    launchable from anywhere. The directory is where the current transcript —
    and so the session the record is read for — is looked up.
    """

    def _get_user_prompt(self, mock_llm) -> str:
        return mock_llm.call_args.kwargs["chat_request"].messages[1].content

    def test_create_app_resolves_the_agent_project_dir_up_front(self, tmp_path, monkeypatch):
        from osprey.interfaces.artifacts.app import create_app

        # The agent's project dir is the rendered config's directory, wherever
        # the gallery itself was launched from.
        monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "render" / "config.yml"))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        app = create_app(workspace_root=tmp_path / "workspace")

        assert app.state.agent_project_dir == tmp_path / "render"

    def test_compose_reads_the_session_of_app_state_not_cwd(
        self, tmp_path, monkeypatch, session_record
    ):
        from pathlib import Path

        from fastapi.testclient import TestClient

        from osprey.interfaces.artifacts.app import create_app

        agent_project_dir = tmp_path / "agent-project"
        agent_project_dir.mkdir()
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()

        app = create_app(workspace_root=tmp_path / "workspace")
        app.state.agent_project_dir = agent_project_dir
        client = TestClient(app)
        entry = _make_artifact(app.state.artifact_store)

        # The gallery process is launched from an unrelated directory, which is
        # what the standalone `osprey artifacts` launch actually does.
        monkeypatch.chdir(elsewhere)
        session_record.serve(
            [
                _node(
                    "tool_call",
                    "c1",
                    "2026-02-22T10:00:00+00:00",
                    {"id": "t1", "name": "mcp__controls__channel_read", "input": {}},
                )
            ]
        )

        mock_llm = AsyncMock(return_value=_llm_json_response())
        p1, p2 = _patch_model_resolution()
        with (
            p1,
            p2,
            patch("osprey.models.completion.aget_chat_completion", mock_llm),
        ):
            resp = client.post(
                "/api/logbook/compose",
                json={"artifact_id": entry.id},
            )

        assert resp.status_code == 200, resp.text
        # The session resolved from the state-held directory rather than the cwd.
        assert [Path(d) for d in session_record.dirs] == [agent_project_dir]
        assert "channel_read" in self._get_user_prompt(mock_llm)


class TestFacilityInThePrompts:
    """The compose prompts name the deployment's facility and no domain of their own."""

    FACILITY = "Example Research Facility"
    ABOUT = "A test stand with two cooling loops."
    SENTENCE = f"The facility is {FACILITY}: {ABOUT}"

    def _facility(self, app_client, tmp_path, identity):
        from osprey_facility.validate import FACILITY_HEADER

        render = tmp_path / "render"
        render.mkdir()
        if identity is not None:
            document = {"schema": FACILITY_HEADER, "identity": identity}
            (render / "facility.json").write_text(json.dumps(document), encoding="utf-8")
        app_client.app.state.agent_project_dir = render

    def _composed_system_message(self, app_client, body):
        entry = _make_artifact(app_client.app.state.artifact_store)
        mock_llm = AsyncMock(return_value=_llm_json_response())
        p1, p2 = _patch_model_resolution()
        with p1, p2, patch("osprey.models.completion.aget_chat_completion", mock_llm):
            resp = app_client.post("/api/logbook/compose", json={"artifact_id": entry.id, **body})
        assert resp.status_code == 200
        return mock_llm.call_args.kwargs["chat_request"].messages[0].content

    def test_the_framework_prompts_name_no_domain(self):
        from osprey.interfaces.artifacts.logbook import BASE_PREAMBLE, SYSTEM_PROMPT

        for prompt in (SYSTEM_PROMPT, BASE_PREAMBLE):
            assert "accelerator" not in prompt.lower()
            assert prompt.startswith("You are a logbook entry composer for a control room. Write ")

    @pytest.mark.parametrize("body", [{}, {"purpose": "anomaly", "detail_level": "brief"}])
    def test_compose_says_the_authored_facility(self, app_client, tmp_path, body):
        self._facility(
            app_client, tmp_path, {"code": "ex", "name": self.FACILITY, "description": self.ABOUT}
        )

        system = self._composed_system_message(app_client, body)

        assert "accelerator" not in system.lower()
        assert system.startswith(
            f"You are a logbook entry composer for a control room. {self.SENTENCE} Write "
        )

    def test_compose_says_the_name_alone_without_a_description(self, app_client, tmp_path):
        self._facility(app_client, tmp_path, {"code": "ex", "name": self.FACILITY})

        system = self._composed_system_message(app_client, {})

        assert f"control room. The facility is {self.FACILITY}. Write " in system

    def test_compose_without_an_identity_sends_the_framework_prompt(self, app_client, tmp_path):
        from osprey.interfaces.artifacts.logbook import SYSTEM_PROMPT

        self._facility(app_client, tmp_path, None)

        assert self._composed_system_message(app_client, {}) == SYSTEM_PROMPT

    def test_compose_with_an_unreadable_facility_file_sends_the_framework_prompt(
        self, app_client, tmp_path, caplog
    ):
        from osprey.interfaces.artifacts.logbook import SYSTEM_PROMPT

        self._facility(app_client, tmp_path, None)
        (tmp_path / "render" / "facility.json").write_text("{not json", encoding="utf-8")

        assert self._composed_system_message(app_client, {}) == SYSTEM_PROMPT
        assert "facility.json" in caplog.text

    def test_the_assembled_prompt_the_panel_shows_says_the_facility(self, app_client, tmp_path):
        self._facility(
            app_client, tmp_path, {"code": "ex", "name": self.FACILITY, "description": self.ABOUT}
        )

        resp = app_client.post("/api/logbook/assemble-prompt", json={})

        assert resp.status_code == 200
        assert self.SENTENCE in resp.json()["prompt"]
        assert "accelerator" not in resp.json()["prompt"].lower()

    def test_a_custom_prompt_is_sent_as_written(self, app_client, tmp_path):
        self._facility(
            app_client, tmp_path, {"code": "ex", "name": self.FACILITY, "description": self.ABOUT}
        )

        system = self._composed_system_message(app_client, {"custom_prompt": "Write a haiku."})

        assert system == "Write a haiku."
