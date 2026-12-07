"""``GET /api/config`` serves the Config form's field types from the settings registry.

The form decides which control a key gets (select, toggle, a map whose children
share one control) from the response's ``fields`` -- each answer drawn from the
packaged settings manifest, not from tables in the page. These tests hold the
served answers to two records:

- ``served_fields.json`` is the exact payload. Changing what the form offers is a
  reviewed diff of that file.
- ``form_answers.json`` is the record of what the form answered before the answers
  moved into the manifest. Every positive answer there must still be served, and
  no key the form renders by value type alone may gain a served control.

``fields`` is the only addition: the rest of the response keeps its shape and values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.cli.profile_conventions import protected_view
from osprey.interfaces.web_terminal.routes import config as config_routes
from osprey.interfaces.web_terminal.routes import router

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "settings_registry"
SERVED_FIELDS = FIXTURES / "served_fields.json"
FORM_ANSWERS = FIXTURES / "form_answers.json"

SAMPLE_CONFIG = """\
project_name: "test-project"

control_system:
  type: "virtual_accelerator"
  writes: never

approval:
  enabled: true
  default_policy: selective
  tools:
    some_tool: always

claude_code:
  effort: high

artifact_server:
  host: "127.0.0.1"
  port: 10200
  auto_launch: true

file_paths:
  agent_data_dir: _agent_data
"""


@pytest.fixture
def project_dir(tmp_path):
    (tmp_path / "config.yml").write_text(SAMPLE_CONFIG, encoding="utf-8")
    return tmp_path


@pytest.fixture
def client(project_dir):
    app = FastAPI()
    app.include_router(router)
    app.state.config_path = project_dir / "config.yml"
    app.state.project_cwd = str(project_dir)
    # The Config panel gate is closed unless the deployment opens it.
    app.state.config_panel_enabled = True
    with TestClient(app) as c:
        yield c


@pytest.fixture
def body(client):
    resp = client.get("/api/config")
    assert resp.status_code == 200
    return resp.json()


@pytest.fixture(scope="module")
def form_answers():
    return json.loads(FORM_ANSWERS.read_text(encoding="utf-8"))


def test_served_fields_equal_the_committed_record(body):
    assert body["fields"] == json.loads(SERVED_FIELDS.read_text(encoding="utf-8"))


def test_served_sections_are_the_recorded_ones(form_answers):
    assert config_routes._AGENT_CONFIG_SECTIONS == form_answers["served_sections"]


def test_every_recorded_form_answer_is_served(body, form_answers):
    for dotted, answer in form_answers["fields"].items():
        assert body["fields"].get(dotted) == answer, dotted


def test_no_key_rendered_by_value_type_gains_a_control(body, form_answers):
    offered = set(body["fields"]) & set(form_answers["renders_by_value_type"])
    assert offered == set()


def test_dropped_answers_are_not_carried_forward(body, form_answers):
    assert set(body["fields"]) & set(form_answers["dropped_dead"]) == set()


def test_a_tool_the_manifest_does_not_list_takes_the_map_item(body, form_answers):
    """``approval.tools.<tool>`` is answered by the map's ``item``, never per tool."""
    probe = f"approval.tools.{form_answers['approval_tools_absent_from_manifest_probe']}"
    assert probe not in body["fields"]
    assert (
        body["fields"]["approval.tools"]["item"] == form_answers["fields"]["approval.tools"]["item"]
    )


def test_fields_do_not_depend_on_the_sections_present(body):
    """Answers cover the served sections, even ones this ``config.yml`` lacks."""
    assert "archiver" not in body["sections"]
    assert set(body["fields"]) == set(json.loads(SERVED_FIELDS.read_text(encoding="utf-8")))


def test_the_rest_of_the_response_is_unchanged(body, project_dir):
    config_path = project_dir / "config.yml"
    raw = config_path.read_text(encoding="utf-8")
    full = yaml.safe_load(raw)
    sections = {key: full[key] for key in config_routes._AGENT_CONFIG_SECTIONS if key in full}
    assert set(body) == {"sections", "raw", "path", "protected", "fields"}
    assert body["sections"] == sections
    assert "file_paths" not in body["sections"]
    assert body["raw"] == raw
    assert body["path"] == str(config_path)
    assert body["protected"] == sorted(
        ".".join(key_path) for key_path in protected_view("config.yml", sections)
    )


def test_fields_are_refused_while_the_panel_is_closed(client):
    client.app.state.config_panel_enabled = False
    assert client.get("/api/config").status_code == 403
