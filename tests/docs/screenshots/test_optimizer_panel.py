"""The OPTIMIZER recipes' app factories (``docs.screenshots.optimizer_panel``).

No browser. The stand-in optimizer service is driven through its own app at a
fixed moment, and the sidecar the factories serve through FastAPI's test
client. Every answer of the stand-in is held to the optimizer service's own
pydantic models, so the stand-in cannot drift from the service it replaces.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from docs.screenshots import optimizer_panel as op
from docs.screenshots.recipes import REGISTRY
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from osprey.interfaces.optimizer_web import knob_history
from osprey.interfaces.optimizer_web.app import app as sidecar_app
from osprey_optimizer.models.api import (
    CurrentJobResponse,
    EnvironmentDetails,
    EnvironmentInfo,
    EnvironmentStatusResponse,
    HistoricalRunDetails,
    InitialBoundsResponse,
    JobResponse,
    ModelFileInfo,
    ResultInfo,
)
from osprey_optimizer.models.config import OptimizationConfig, Preset
from osprey_optimizer.models.protocols import PVReading

#: A fixed moment for the stand-in's times: 2026-12-19 15:20 UTC.
EPOCH = datetime(2026, 12, 19, 15, 20, tzinfo=UTC).timestamp()

_FACTORY_PREFIX = "docs.screenshots.optimizer_panel:"
#: Every factory a recipe of the registry names in this module.
_FACTORIES = sorted(
    {
        shot.app_factory.removeprefix(_FACTORY_PREFIX)
        for shot in REGISTRY
        if shot.app_factory and shot.app_factory.startswith(_FACTORY_PREFIX)
    }
)


def test_recipes_import_without_the_optimizer_package() -> None:
    """The docs build reads the recipes in an environment without the package."""
    code = (
        "import sys; sys.modules['osprey_optimizer'] = None; "
        "from docs.screenshots.recipes import caption_substitutions; caption_substitutions({})"
    )
    root = Path(__file__).resolve().parents[3]
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.fixture
def stub(monkeypatch) -> Iterator[TestClient]:
    """The stand-in service, every scenario at :data:`EPOCH`."""
    monkeypatch.setattr(op, "_EPOCHS", dict.fromkeys(op.SCENARIOS, EPOCH))
    with TestClient(op.stub_app()) as client:
        yield client


Read = tuple[str, dict[str, Any] | None, TypeAdapter | None]


def _reads(client: TestClient, scenario: str) -> Iterator[Read]:
    """Every read the panel makes of the service in ``scenario``, with its model."""
    base = f"/s/{scenario}"
    yield f"{base}/health", None, None
    yield f"{base}/environments", None, TypeAdapter(list[EnvironmentInfo])
    yield f"{base}/models", None, TypeAdapter(list[ModelFileInfo])
    yield f"{base}/jobs", None, TypeAdapter(list[JobResponse])
    yield f"{base}/jobs/current", None, TypeAdapter(CurrentJobResponse)
    yield f"{base}/results", None, TypeAdapter(list[ResultInfo])
    target = {"target": op.TARGET}
    readings = TypeAdapter(dict[str, PVReading])
    for env in op.environment_names():
        details = client.get(f"{base}/environments/{env}").json()
        knobs = {"names": list(details["variables"]), **target}
        observables = {"names": list(details["observables"]), **target}
        yield f"{base}/environments/{env}", None, TypeAdapter(EnvironmentDetails)
        yield f"{base}/environments/{env}/presets", None, TypeAdapter(dict[str, Preset])
        yield f"{base}/environments/{env}/status", target, TypeAdapter(EnvironmentStatusResponse)
        yield f"{base}/environments/{env}/variables", knobs, readings
        yield f"{base}/environments/{env}/observables", observables, readings
        bounds = TypeAdapter(InitialBoundsResponse)
        yield f"{base}/environments/{env}/initial-bounds", target, bounds
        for preset in op.environment_file(env).presets:
            yield f"{base}/environments/{env}/initial-bounds", {**target, "preset": preset}, bounds
    job_ids = set()
    current = client.get(f"{base}/jobs/current").json()["job_id"]
    if current:
        job_ids.add(current)
    for stored in client.get(f"{base}/results").json():
        yield f"{base}/results/{stored['run_id']}", None, TypeAdapter(HistoricalRunDetails)
        if client.get(f"{base}/jobs/{stored['job_id']}").status_code == 200:
            job_ids.add(stored["job_id"])
    for job_id in sorted(job_ids):
        yield f"{base}/jobs/{job_id}", None, TypeAdapter(JobResponse)
        yield f"{base}/jobs/{job_id}", {"detail": "full"}, TypeAdapter(JobResponse)
        yield f"{base}/jobs/{job_id}/config", None, TypeAdapter(OptimizationConfig)


@pytest.mark.parametrize("scenario", sorted(op.SCENARIOS))
def test_every_read_answers_in_the_shape_of_the_service_model(stub, scenario) -> None:
    for path, params, model in _reads(stub, scenario):
        response = stub.get(path, params=params)
        assert response.status_code == 200, (path, params, response.text)
        body = response.json()
        if model is None:
            continue
        # A round trip through the service's model gives back the same JSON:
        # no field the model lacks, none it would add, no value it would change.
        assert model.dump_python(model.validate_python(body), mode="json") == body, (path, params)


@pytest.mark.parametrize("scenario", sorted(op.SCENARIOS))
def test_a_stored_runs_config_is_a_config_the_service_stored(stub, scenario) -> None:
    for stored in stub.get(f"/s/{scenario}/results").json():
        details = stub.get(f"/s/{scenario}/results/{stored['run_id']}").json()
        config = dict(details["config"])
        # The service keeps the run's starting point beside the config it ran.
        assert config.pop("snapshots") == {"initial": details["initial_point"]}
        OptimizationConfig.model_validate(config)


def test_the_revision_of_a_draft_is_the_one_the_service_computes(stub) -> None:
    job_id = stub.get("/s/tutorial-draft/jobs/current").json()["job_id"]
    response = stub.get(f"/s/tutorial-draft/jobs/{job_id}/config")
    stored = OptimizationConfig.model_validate(response.json())
    revision = hashlib.sha256(stored.model_dump_json().encode()).hexdigest()
    assert response.headers["X-Config-Revision"] == revision


def test_an_unknown_job_is_a_404_as_on_the_service(stub) -> None:
    assert stub.get("/s/draft/jobs/no-such-job").status_code == 404
    assert stub.get("/s/draft/jobs/no-such-job/config").status_code == 404


def _job(stub: TestClient, scenario: str) -> dict[str, Any]:
    job_id = stub.get(f"/s/{scenario}/jobs/current").json()["job_id"]
    return stub.get(f"/s/{scenario}/jobs/{job_id}", params={"detail": "full"}).json()


def test_the_tutorials_run_is_the_run_its_page_describes(stub) -> None:
    job_id = stub.get("/s/tutorial-draft/jobs/current").json()["job_id"]
    config = stub.get(f"/s/tutorial-draft/jobs/{job_id}/config").json()
    now = op.SETPOINTS[op.HCM_01]
    window = config["variable_overrides"][op.HCM_01]
    assert config["environment_name"] == op.HORIZONTAL
    assert config["preset"] == "gentle"
    assert config["variables"] == [op.HCM_01]
    assert (window["min"], window["max"], window["step_size"]) == pytest.approx(
        (now - 1, now + 1, 0.01)
    )
    assert (config["algorithm"], config["n_iterations"]) == ("upper_confidence_bound", 15)
    assert config["on_complete"] == "apply_best"

    waiting = _job(stub, "tutorial-waiting")["write_authorization"]
    assert waiting["state"] == "awaiting"
    assert re.fullmatch(r"[0-9a-f]{32}", waiting["id"])
    assert waiting["owner"] == op.OWNER
    # 17 evaluations and the write of Apply best.
    assert waiting["steps"] == 18
    assert waiting["channels"] == {op.HCM_01: [window["min"], window["max"]]}

    running = _job(stub, "tutorial-running")
    assert (len(running["data"]), running["total_evaluations"]) == (8, 17)

    completed = _job(stub, "tutorial-completed")
    assert (len(completed["data"]), completed["status"]) == (17, "completed")


def test_each_value_a_run_wrote_is_inside_its_window_on_the_step_grid(stub) -> None:
    for scenario in ("running", "completed", "tutorial-running", "tutorial-completed"):
        runs = []
        for stored in stub.get(f"/s/{scenario}/results").json():
            details = stub.get(f"/s/{scenario}/results/{stored['run_id']}").json()
            runs.append((details["config"], details["data_records"]))
        job = _job(stub, scenario)
        config = stub.get(f"/s/{scenario}/jobs/{job['job_id']}/config").json()
        runs.append((config, job["data"]))
        for config, rows in runs:
            for row in rows:
                for knob, window in config["variable_overrides"].items():
                    assert window["min"] - 1e-9 <= row[knob] <= window["max"] + 1e-9
                    steps = (row[knob] - window["min"]) / window["step_size"]
                    assert steps == pytest.approx(round(steps), abs=1e-6)


def test_times_are_relative_to_the_moment_the_factory_built_the_app(monkeypatch) -> None:
    later = EPOCH + 86400 + 3 * 3600
    for moment in (EPOCH, later):
        monkeypatch.setattr(op, "_EPOCHS", {"tutorial-draft": moment})
        with TestClient(op.stub_app()) as client:
            job_id = client.get("/s/tutorial-draft/jobs/current").json()["job_id"]
            job = client.get(f"/s/tutorial-draft/jobs/{job_id}").json()
            runs = client.get("/s/tutorial-draft/results").json()
        created = datetime.fromisoformat(job["created_at"]).timestamp()
        # The review counts the 10 minutes a draft is kept from its creation.
        assert moment - created == op.DRAFT_AGE_S
        day = datetime.fromtimestamp(moment, tz=UTC).date()
        days = [datetime.strptime(r["timestamp"], "%Y-%m-%d_%H-%M-%S").date() for r in runs]
        assert days == [day, day, day - timedelta(days=1), day - timedelta(days=1)]


@pytest.mark.parametrize("scenario", ["draft", "tutorial-draft"])
def test_each_knob_history_covers_its_window_and_zooms_its_bar_as_the_pages_say(
    stub, scenario
) -> None:
    job_id = stub.get(f"/s/{scenario}/jobs/current").json()["job_id"]
    config = stub.get(f"/s/{scenario}/jobs/{job_id}/config").json()
    for knob, window in config["variable_overrides"].items():
        values = op.history(knob, 30 * 144)
        low, high = min(values), max(values)
        # No "The range goes beyond the values of the last 30 days" under the bar.
        assert low <= window["min"] and window["max"] <= high
        # A bar zooms when what it draws spans less than a quarter of the safe range.
        assert (high - low) < 0.25 * 24.0


def _unset(monkeypatch, name: str) -> None:
    """Unset ``name`` for the test, and put back what it was after it."""
    monkeypatch.setenv(name, "")
    monkeypatch.delenv(name)


@pytest.fixture
def isolated(monkeypatch) -> None:
    """The process settings a factory changes, put back after the test."""
    _unset(monkeypatch, "OPTIMIZER_URL")
    monkeypatch.setattr(op, "_EPOCHS", {})


@pytest.mark.usefixtures("isolated")
@pytest.mark.parametrize("factory", _FACTORIES)
def test_each_factory_serves_the_sidecar_over_its_scenario(factory) -> None:
    served = getattr(op, factory)()

    assert served.app is sidecar_app
    url = os.environ["OPTIMIZER_URL"]
    assert served.optimizer_url == url
    if factory == "unreachable":
        assert url == op.closed_url()
        with pytest.raises(httpx.ConnectError):
            httpx.get(f"{url}/jobs/current", timeout=5)
        return
    stub_url, _, scenario = url.rpartition("/s/")
    assert stub_url == op.stub_url()
    assert scenario in op.SCENARIOS
    assert httpx.get(f"{url}/jobs/current", timeout=5).status_code == 200


@pytest.mark.usefixtures("isolated")
def test_the_served_sidecar_names_the_owner_and_holds_the_settings_while_it_runs(
    monkeypatch,
) -> None:
    _unset(monkeypatch, "OSPREY_TERMINAL_USER")
    reader = knob_history.read_means
    served = op.nothing_yet()
    with TestClient(served) as client:
        # Without an owner the review holds "No account" in place of "Ready to start".
        assert client.get("/relay/session").json() == {"owner": op.OWNER}
        assert 'data-facility-timezone="UTC"' in client.get(op.PANEL_PATH).text
        frame = client.get(op.FRAME_PATH, params={"theme": "dark"})
        assert frame.status_code == 200
        assert "<iframe" in frame.text and op.PANEL_PATH in frame.text
        history = client.get(
            "/knob-history", params={"target": op.TARGET, "channels": [op.VCM_01]}
        ).json()
        assert history["available"] is True
        drawn = history["channels"][op.VCM_01]
        spell = op.SPELLS[op.VCM_01][0]
        assert (drawn["min"], drawn["max"]) == (spell.low, spell.high)
    assert knob_history.read_means is reader
    assert "OSPREY_TERMINAL_USER" not in os.environ
    assert "OPTIMIZER_URL" not in os.environ


@pytest.mark.usefixtures("isolated")
def test_the_unreachable_sidecar_answers_each_read_with_a_502() -> None:
    with TestClient(op.unreachable()) as client:
        assert client.get("/jobs/current").status_code == 502
        assert client.get("/environments").status_code == 502
