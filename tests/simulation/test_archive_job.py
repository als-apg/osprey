"""The archive job: the one place a deployment's model is built for its stored history.

A deployment's engines are installed in the virtual accelerator's image alone,
so everything that reads the archive composite — the base seed, the scenario
window rewrite, a session history's plots — is an operation of
``osprey.simulation.archive_job``, which runs in that image. These tests run
the operations in process and the entry point as the process it is:

* the request and the answer are plain JSON, and the answer is the only thing
  on standard output;
* the store is reached at the address and with the password the container was
  handed, never through the caller's ``.env``;
* a base seed leaves a manifest that matches the fingerprint the host computes
  without a model, so the next start reads the store as seeded;
* no host-side module of the framework builds the composite.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.simulation import archive_job
from osprey.simulation.apply import ArchiverSeedResult, archiver_collection
from osprey_connectors.simulation.archive import (
    DATE_FIELD,
    MANIFEST_ID,
    SeedKnobs,
    SeedState,
    compare_fingerprint,
    seed_fingerprint,
    waveform_collection,
)
from osprey_connectors.simulation.view import SimulatorView
from tests._simulator_view import write_texture_view

SRC = Path(__file__).resolve().parents[2] / "src" / "osprey"

PRESSURE = "SR:VAC:IP07:PRESSURE"
T0 = datetime(2026, 3, 14, 9, 26, tzinfo=UTC)
KNOBS = SeedKnobs(retention_days=1, hot_span_hours=1, hot_cadence_sec=10, tail_cadence_sec=60)
SPIKE = {"shape": "spike", "at_offset": -7200.0, "amplitude": 5e-9, "width": 60.0}

STORE_BACKED = pytest.mark.xdist_group("docker")


def _project(root: Path, store: dict[str, Any] | None = None) -> Path:
    """A flat project: ``config.yml`` beside a one-channel view with one scenario."""
    write_texture_view(
        root,
        {PRESSURE: {"start": 1e-9}},
        {"burst": {"archiver": [{"channel": PRESSURE, "events": [SPIKE]}]}},
    )
    config: dict[str, Any] = {}
    if store is not None:
        config["archiver"] = {"type": "mongodb_archiver", "mongodb_archiver": store}
    (root / "config.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return root


def _seed_request(names: list[str] | None = None) -> dict[str, Any]:
    return archive_job.seed_base_request(
        names or [],
        T0.timestamp(),
        t0=T0,
        knobs={
            "retention_days": KNOBS.retention_days,
            "hot_span_hours": KNOBS.hot_span_hours,
            "hot_cadence_sec": KNOBS.hot_cadence_sec,
            "tail_cadence_sec": KNOBS.tail_cadence_sec,
        },
        compression="zstd",
    )


def _no_store() -> dict[str, Any]:
    raise AssertionError("the operation opened the store")


# -- the request -----------------------------------------------------------------


def test_a_request_is_plain_json() -> None:
    request = _seed_request(["burst"])

    assert json.loads(json.dumps(request)) == request
    assert request["op"] == archive_job.SEED_BASE_OP


def test_an_unknown_operation_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'compact'"):
        archive_job.execute(
            {"op": "compact"}, project_dir=_project(tmp_path), config={}, store=_no_store
        )


def test_the_job_refuses_a_render_without_a_simulator_view(tmp_path: Path) -> None:
    """No view, no seed: the job never invents a namespace either."""
    with pytest.raises(RuntimeError, match="no simulator view"):
        archive_job.open_archive(tmp_path, [], None)


# -- where the store is, inside the container ---------------------------------------

HOST_SIDE_STORE = {
    "host": "localhost",
    "port": 27117,
    "name": "osprey_archiver",
    "collection": "pv_history",
    "auth": {"source": "admin", "username": "osprey", "password_env": "MONGO_ROOT_PASSWORD"},
    "timeout_s": 5,
}


def test_the_store_is_addressed_as_the_container_was_told(monkeypatch: pytest.MonkeyPatch) -> None:
    """The config's address is the host's; inside the network it names this container."""
    monkeypatch.setenv("OSPREY_ARCHIVER_MONGODB_HOST", "archiver-mongodb")
    monkeypatch.setenv("OSPREY_ARCHIVER_MONGODB_PORT", "27017")

    store = archive_job.container_store(
        {"archiver": {"mongodb_archiver": HOST_SIDE_STORE}}, {"MONGO_ROOT_PASSWORD": "minted"}
    )

    assert (store["host"], store["port"]) == ("archiver-mongodb", 27017)
    assert store["password"] == "minted"
    assert (store["database"], store["collection"]) == ("osprey_archiver", "pv_history")
    assert (store["username"], store["auth_source"]) == ("osprey", "admin")


def test_the_password_is_the_containers_own_never_a_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The job is handed its credential by compose. A ``.env`` lying in its working
    directory belongs to nobody the job answers to."""
    (tmp_path / ".env").write_text("MONGO_ROOT_PASSWORD=from-a-file\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MONGO_ROOT_PASSWORD", raising=False)

    with pytest.raises(RuntimeError, match="holds no MONGO_ROOT_PASSWORD"):
        archive_job.container_store({"archiver": {"mongodb_archiver": HOST_SIDE_STORE}})

    monkeypatch.setenv("MONGO_ROOT_PASSWORD", "from-the-container")
    store = archive_job.container_store({"archiver": {"mongodb_archiver": HOST_SIDE_STORE}})
    assert store["password"] == "from-the-container"


def test_without_an_override_the_configured_address_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OSPREY_ARCHIVER_MONGODB_HOST", raising=False)
    monkeypatch.delenv("OSPREY_ARCHIVER_MONGODB_PORT", raising=False)

    store = archive_job.container_store(
        {"archiver": {"mongodb_archiver": HOST_SIDE_STORE}}, {"MONGO_ROOT_PASSWORD": "pw"}
    )

    assert (store["host"], store["port"]) == ("localhost", 27117)


@pytest.mark.parametrize(
    "block", [None, {"url": "mongodb+srv://elsewhere", "host": "h"}, {"name": "no-host"}]
)
def test_a_store_this_deployment_does_not_write_is_refused(block: dict[str, Any] | None) -> None:
    config = {"archiver": {"mongodb_archiver": block}} if block is not None else {}

    with pytest.raises(RuntimeError, match="names no archive store to write"):
        archive_job.container_store(config, {"MONGO_ROOT_PASSWORD": "pw"})


def test_the_host_rule_is_untouched_by_the_container_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the host the password still comes from the project's ``.env`` by name,
    never from the environment, whatever the job's container reads."""
    from osprey.simulation.apply import archiver_store_connection

    monkeypatch.setenv("MONGO_ROOT_PASSWORD", "exported-for-another-deployment")
    monkeypatch.setenv("OSPREY_ARCHIVER_MONGODB_HOST", "archiver-mongodb")
    (tmp_path / ".env").write_text("MONGO_ROOT_PASSWORD=this-project\n", encoding="utf-8")

    store = archiver_store_connection({"archiver": {"mongodb_archiver": HOST_SIDE_STORE}}, tmp_path)

    assert store is not None
    assert store["password"] == "this-project"
    assert (store["host"], store["port"]) == ("localhost", 27117)


@pytest.mark.parametrize(
    ("config_file", "project"),
    [("/app/project/build/config.yml", "/app/project"), ("/srv/render/config.yml", "/srv/render")],
)
def test_the_project_is_the_repo_of_a_render_or_the_render_itself(
    config_file: str, project: str
) -> None:
    assert archive_job.project_of_config(Path(config_file)) == Path(project)


# -- the operations, against a store -----------------------------------------------


@pytest.fixture
def stored_project(tmp_path: Path, mongodb_container: dict[str, Any]):
    """A project whose config names a database of its own in the session's store."""
    block = {
        "host": mongodb_container["host"],
        "port": mongodb_container["port"],
        "name": "archive_job_db",
        "collection": "pv_history",
        "auth": {
            "source": "admin",
            "username": mongodb_container["username"],
            "password_env": "MONGO_ROOT_PASSWORD",
        },
        "timeout_s": 10,
    }
    root = _project(tmp_path / "project", block)
    config = yaml.safe_load((root / "config.yml").read_text(encoding="utf-8"))
    store = archive_job.container_store(
        config, {"MONGO_ROOT_PASSWORD": str(mongodb_container["password"])}
    )
    waveforms = {**store, "collection": waveform_collection(store["collection"])}
    try:
        yield root, config, store
    finally:
        for parameters in (store, waveforms):
            with archiver_collection(parameters) as collection:
                collection.drop()


@STORE_BACKED
def test_a_base_seed_replaces_both_collections_and_reports_what_it_wrote(stored_project) -> None:
    root, config, store = stored_project
    waveforms = {**store, "collection": waveform_collection(store["collection"])}
    with archiver_collection(store) as collection:
        collection.insert_one({"stale": True})
    with archiver_collection(waveforms) as traces:
        traces.insert_one({"stale": True})
    events: list[dict[str, Any]] = []

    result = archive_job.execute(
        _seed_request(), project_dir=root, config=config, store=lambda: store, emit=events.append
    )

    with archiver_collection(store) as collection:
        assert collection.count_documents({"stale": True}) == 0
        assert collection.count_documents({DATE_FIELD: {"$exists": True}}) == result["documents"]
        assert collection.find_one({"_id": MANIFEST_ID}) is not None
    with archiver_collection(waveforms) as traces:
        assert traces.count_documents({"stale": True}) == 0
    assert result["documents"] > 0
    assert result["channels"] == 1
    assert result["end_s"] == pytest.approx(T0.timestamp(), abs=KNOBS.hot_cadence_sec)
    assert json.loads(json.dumps(result)) == result
    assert events and {event["event"] for event in events} == {"progress"}
    assert events[0]["channels"] == 1


@STORE_BACKED
def test_the_seeded_manifest_matches_the_fingerprint_the_host_computes(stored_project) -> None:
    """The host decides MATCH / ABSENT / MISMATCH from the view's channel list and
    the knobs, with no model. That only works if the job, which seeds from the
    composite, writes the manifest of exactly that fingerprint — otherwise every
    start would read its own seed as a mismatch and rebuild it."""
    root, config, store = stored_project
    host_side = seed_fingerprint(
        KNOBS, sorted(SimulatorView.of_project(root).channels()), compression="zstd"
    )
    with archiver_collection(store) as collection:
        assert compare_fingerprint(collection, host_side).state is SeedState.ABSENT

    archive_job.execute(_seed_request(), project_dir=root, config=config, store=lambda: store)

    with archiver_collection(store) as collection:
        assert compare_fingerprint(collection, host_side).state is SeedState.MATCH


@STORE_BACKED
def test_a_model_that_fails_to_build_drops_nothing(
    stored_project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The composite is built before the first collection is dropped: a deployment
    whose model cannot be solved keeps the history it had."""
    root, config, store = stored_project
    with archiver_collection(store) as collection:
        collection.insert_one({"kept": True})

    def _engine_missing(*args: Any, **kwargs: Any):
        raise RuntimeError("GATE_A: engine-missing")

    monkeypatch.setattr(archive_job, "open_archive", _engine_missing)
    with pytest.raises(RuntimeError, match="engine-missing"):
        archive_job.execute(_seed_request(), project_dir=root, config=config, store=lambda: store)

    with archiver_collection(store) as collection:
        assert collection.count_documents({"kept": True}) == 1


@STORE_BACKED
def test_the_rewrite_reports_an_unseeded_store_without_solving_a_model(
    stored_project, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, store = stored_project

    def _no_model(*args: Any, **kwargs: Any):
        raise AssertionError("an unseeded store cost a solve")

    monkeypatch.setattr(archive_job, "open_archive", _no_model)
    report = archive_job.execute(
        {"op": "rewrite-windows", "names": ["burst"], "applied_at_s": T0.timestamp()},
        project_dir=root,
        config=config,
        store=lambda: store,
    )

    assert "holds no history yet" in ArchiverSeedResult.from_report(report).skipped


@STORE_BACKED
def test_the_rewrite_writes_the_event_into_the_seeded_store(stored_project) -> None:
    root, config, store = stored_project
    config = {**config, "va_archiver": _seed_request()["knobs"]}
    archive_job.execute(_seed_request(), project_dir=root, config=config, store=lambda: store)

    report = archive_job.execute(
        {
            "op": "rewrite-windows",
            "names": ["burst"],
            "applied_at_s": T0.timestamp(),
            "persisted_applied_at_s": T0.timestamp(),
        },
        project_dir=root,
        config=config,
        store=lambda: store,
    )

    result = ArchiverSeedResult.from_report(json.loads(json.dumps(report)))
    assert result.skipped is None
    assert result.channels == (PRESSURE,)
    assert result.updated > 0
    assert result.inserted > 0


def test_an_unreachable_store_is_named_with_what_to_check(tmp_path: Path) -> None:
    root = _project(tmp_path)
    store = archive_job.container_store(
        {"archiver": {"mongodb_archiver": {**HOST_SIDE_STORE, "port": 1, "timeout_s": 1}}},
        {"MONGO_ROOT_PASSWORD": "pw"},
    )
    store["timeout_s"] = 0.2

    with pytest.raises(RuntimeError, match=r"(?s)localhost:1 did not accept.*osprey up") as caught:
        archive_job.execute(
            {"op": "rewrite-windows", "names": [], "applied_at_s": T0.timestamp()},
            project_dir=root,
            config={},
            store=lambda: store,
        )
    assert "osprey status" in str(caught.value)


def test_session_plots_open_no_store(tmp_path: Path) -> None:
    """Rendering a plot reads the model, not the store: the job must run for a
    start that has not brought the store up yet."""
    report = archive_job.execute(
        {
            "op": "session-plots",
            "names": ["burst"],
            "scenarios": ["burst"],
            "applied_at": T0.isoformat(),
            "zone": None,
        },
        project_dir=_project(tmp_path),
        config={},
        store=_no_store,
    )

    assert report == {"plots": []}


# -- the process -------------------------------------------------------------------


def _run_job(project: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "osprey.simulation.archive_job", *arguments],
        capture_output=True,
        text=True,
        env={**_clean_env(), "CONFIG_FILE": str(project / "config.yml")},
        cwd=project,
        timeout=120,
        check=False,
    )


def _clean_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key != "CONFIG_FILE"}


def test_the_process_answers_one_result_line_on_stdout(tmp_path: Path) -> None:
    project = _project(tmp_path)
    request = {
        "op": "session-plots",
        "names": [],
        "scenarios": [],
        "applied_at": T0.isoformat(),
        "zone": None,
    }

    done = _run_job(project, json.dumps(request))

    assert done.returncode == 0, done.stderr
    assert [json.loads(line) for line in done.stdout.splitlines()] == [
        {"event": "result", "plots": []}
    ]


def test_the_process_answers_a_refusal_as_one_error_line_and_exits_non_zero(
    tmp_path: Path,
) -> None:
    done = _run_job(_project(tmp_path), json.dumps({"op": "compact"}))

    assert done.returncode == 1
    (event,) = (json.loads(line) for line in done.stdout.splitlines())
    assert event["event"] == "error"
    assert event["kind"] == "ValueError"
    assert "'compact'" in event["message"]
    # The traceback is diagnostics: it goes where the caller spools it.
    assert "Traceback" in done.stderr


@pytest.mark.parametrize("arguments", [(), ("{}", "{}"), ("not json",), ("[1, 2]",)])
def test_a_malformed_invocation_is_answered_not_crashed(
    tmp_path: Path, arguments: tuple[str, ...]
) -> None:
    done = _run_job(_project(tmp_path), *arguments)

    assert done.returncode == 1
    (event,) = (json.loads(line) for line in done.stdout.splitlines())
    assert event["event"] == "error"


def test_what_an_operation_prints_never_reaches_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    """An engine prints what it likes. Standard output is the answer and nothing
    else, so descriptor 1 is pointed at standard error before any model runs."""
    project = _project(tmp_path)
    monkeypatch.setenv("CONFIG_FILE", str(project / "config.yml"))

    def _chatty(request: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        print(f"an engine's banner for {request['op']}")
        os.write(1, b"written straight to descriptor 1\n")
        kwargs["emit"]({"event": "progress", "documents": 1, "channels": 1})
        return {"documents": 1}

    monkeypatch.setattr(archive_job, "execute", _chatty)

    assert archive_job.main(['{"op": "seed-base"}']) == 0

    out, err = capfd.readouterr()
    assert [json.loads(line) for line in out.splitlines()] == [
        {"event": "progress", "documents": 1, "channels": 1},
        {"event": "result", "documents": 1},
    ]
    assert "written straight to descriptor 1" in err


# -- nothing else builds the model --------------------------------------------------

ARCHIVE_MODULE = "osprey_connectors.simulation.archive"

#: The one module of the framework that builds the archive composite.
THE_JOB = SRC / "simulation" / "archive_job.py"


def _builds_the_archive(path: Path) -> list[int]:
    """Lines of ``path`` that reach ``archive.build`` or construct the composite."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    type_checking: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            type_checking.update(id(child) for child in ast.walk(node))
    aliases: set[str] = set()
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == ARCHIVE_MODULE:
            for name in node.names:
                if name.name == "build":
                    lines.append(node.lineno)
                elif name.name == "ArchiveComposite" and id(node) not in type_checking:
                    lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module == "osprey_connectors.simulation":
            aliases.update(n.asname or n.name for n in node.names if n.name == "archive")
        elif isinstance(node, ast.Import):
            aliases.update(n.asname or n.name for n in node.names if n.name == ARCHIVE_MODULE)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in ("build", "ArchiveComposite")
            and ast.unparse(node.value) in aliases
        ):
            lines.append(node.lineno)
    return sorted(set(lines))


def test_the_guard_sees_the_job_build_the_composite() -> None:
    """Not vacuous: the scan finds the build where it does happen."""
    assert _builds_the_archive(THE_JOB)


def test_no_other_module_of_the_framework_builds_the_archive_composite() -> None:
    """The model's engine is installed in the virtual accelerator's image alone.

    A module that builds the composite runs wherever it is imported — the
    process that runs ``osprey up`` or ``osprey sim apply`` — where a declared
    engine is missing. Everything that needs the composite asks the archive job.
    """
    offenders = {
        str(path.relative_to(SRC)): lines
        for path in sorted(SRC.rglob("*.py"))
        if path != THE_JOB and (lines := _builds_the_archive(path))
    }

    assert offenders == {}


@pytest.mark.parametrize(
    "module",
    ["deployment/container_lifecycle.py", "simulation/apply.py", "simulation/session_artifacts.py"],
)
def test_the_host_side_callers_are_covered_by_the_scan(module: str) -> None:
    assert (SRC / module).is_file()


# -- the host hands the work over -----------------------------------------------------


def _no_model_here(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any build of the archive composite in this process a failure."""
    from osprey_connectors.simulation import archive

    def _refuse(*args: Any, **kwargs: Any):
        raise AssertionError("the host built the archive composite")

    monkeypatch.setattr(archive, "build", _refuse)


def test_a_scenario_apply_hands_the_rebuild_to_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The host states the set, the apply time and the archive's shape and solves
    nothing: the scenario state lives outside the render the job reads, and the
    shape is the one a deploy seeds, so the next start finds the store matching."""
    import dataclasses

    from osprey.simulation.apply import apply_scenarios

    root = _project(tmp_path, HOST_SIDE_STORE)
    (root / ".env").write_text("MONGO_ROOT_PASSWORD=pw\n", encoding="utf-8")
    _no_model_here(monkeypatch)
    requests: list[dict[str, Any]] = []

    def job(request: dict[str, Any]) -> dict[str, Any]:
        requests.append(dict(request))
        return ArchiverSeedResult(channels=(PRESSURE,), updated=7, generated=40).as_report()

    result = apply_scenarios(
        root, ["burst"], seed_logbook=False, rebuild=True, now=T0, archive_job=job
    )

    assert requests == [
        {
            "op": "rebuild-archive",
            "names": ["burst"],
            "applied_at_s": T0.timestamp(),
            "knobs": dataclasses.asdict(SeedKnobs()),
            "compression": "zstd",
        }
    ]
    assert result.archiver is not None
    assert result.archiver.generated == 40
    assert result.archiver.channels == (PRESSURE,)


def _rebuild_request(names: list[str], at: datetime) -> dict[str, Any]:
    return {
        "op": "rebuild-archive",
        "names": names,
        "applied_at_s": at.timestamp(),
        "knobs": _seed_request()["knobs"],
        "compression": "zstd",
    }


@STORE_BACKED
def test_the_rebuild_reports_an_unseeded_store_without_solving_a_model(
    stored_project, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, store = stored_project

    def _no_model(*args: Any, **kwargs: Any):
        raise AssertionError("an unseeded store cost a solve")

    monkeypatch.setattr(archive_job, "open_archive", _no_model)
    before = _plant_unseeded_documents(store)
    report = archive_job.execute(
        _rebuild_request(["burst"], T0), project_dir=root, config=config, store=lambda: store
    )

    assert "holds no history yet" in ArchiverSeedResult.from_report(report).skipped
    assert _documents(store) == before


def _documents(store: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Every document of the archive and of its waveform sibling, in insertion order."""
    waveforms = {**store, "collection": waveform_collection(store["collection"])}
    with archiver_collection(store) as collection, archiver_collection(waveforms) as traces:
        return list(collection.find().sort("_id")), list(traces.find().sort("_id"))


def _plant_unseeded_documents(store: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Documents a store holds that no deploy seeded: no manifest, both collections."""
    waveforms = {**store, "collection": waveform_collection(store["collection"])}
    with archiver_collection(store) as collection, archiver_collection(waveforms) as traces:
        collection.insert_many([{DATE_FIELD: T0, PRESSURE: 7e-9}, {DATE_FIELD: T0, "kept": 1}])
        traces.insert_one({DATE_FIELD: T0, "trace": [1.0, 2.0]})
        assert collection.find_one({"_id": MANIFEST_ID}) is None
    return _documents(store)


@STORE_BACKED
@pytest.mark.usefixtures("archive_jobs_in_process")
def test_an_apply_keeps_every_document_of_a_store_no_deploy_seeded(
    stored_project, mongodb_container: dict[str, Any]
) -> None:
    """The whole apply path, rebuild asked for: a store without a manifest is not touched."""
    from osprey.simulation.apply import apply_scenarios

    root, _config, store = stored_project
    (root / ".env").write_text(
        f"MONGO_ROOT_PASSWORD={mongodb_container['password']}\n", encoding="utf-8"
    )
    before = _plant_unseeded_documents(store)

    result = apply_scenarios(root, ["burst"], seed_logbook=False, rebuild=True, now=T0)

    assert result.archiver is not None
    assert "holds no history yet" in (result.archiver.skipped or "")
    assert _documents(store) == before


@STORE_BACKED
def test_the_rebuild_replaces_both_collections_up_to_the_apply_time(stored_project) -> None:
    root, config, store = stored_project
    config = {**config, "va_archiver": _seed_request()["knobs"]}
    archive_job.execute(_seed_request(), project_dir=root, config=config, store=lambda: store)
    waveforms = {**store, "collection": waveform_collection(store["collection"])}
    with archiver_collection(store) as collection:
        collection.insert_one({DATE_FIELD: T0, "recorded": True})
    with archiver_collection(waveforms) as traces:
        traces.insert_one({DATE_FIELD: T0, "recorded": True})
    later = T0 + timedelta(hours=1)

    report = archive_job.execute(
        _rebuild_request(["burst"], later), project_dir=root, config=config, store=lambda: store
    )

    result = ArchiverSeedResult.from_report(json.loads(json.dumps(report)))
    assert result.skipped is None
    assert result.generated > 0
    assert result.channels == (PRESSURE,)
    with archiver_collection(store) as collection:
        assert collection.count_documents({"recorded": True}) == 0
        manifest = collection.find_one({"_id": MANIFEST_ID})
        assert manifest["generated_until"].replace(tzinfo=UTC) == later
        assert manifest["touched_windows"]
    with archiver_collection(waveforms) as traces:
        assert traces.count_documents({"recorded": True}) == 0


@STORE_BACKED
def test_a_model_that_fails_to_build_keeps_the_archive_the_rebuild_would_replace(
    stored_project, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, config, store = stored_project
    archive_job.execute(_seed_request(), project_dir=root, config=config, store=lambda: store)
    with archiver_collection(store) as collection:
        collection.insert_one({"kept": True})

    def _engine_missing(*args: Any, **kwargs: Any):
        raise RuntimeError("GATE_A: engine-missing")

    monkeypatch.setattr(archive_job, "open_archive", _engine_missing)
    with pytest.raises(RuntimeError, match="engine-missing"):
        archive_job.execute(
            _rebuild_request(["burst"], T0), project_dir=root, config=config, store=lambda: store
        )

    with archiver_collection(store) as collection:
        assert collection.count_documents({"kept": True}) == 1


def test_a_project_without_a_stored_archive_starts_no_job(tmp_path: Path) -> None:
    from osprey.simulation.apply import apply_scenarios

    def job(request: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"a job was started for {request}")

    result = apply_scenarios(
        _project(tmp_path), ["burst"], seed_logbook=False, rebuild=True, now=T0, archive_job=job
    )

    assert result.archiver is not None
    assert result.archiver.skipped == "project declares no MongoDB archive"


def test_the_rewrite_is_refused_before_activation_when_the_render_holds_no_job(
    tmp_path: Path,
) -> None:
    """A render with a stored archive and no archive job cannot reach the model's
    image. ``osprey sim apply`` says so while the scenario is still inactive,
    and never falls back to solving in its own process."""
    from osprey.simulation.apply import persisted_apply_time, preflight_archive_rewrite

    root = _project(tmp_path, HOST_SIDE_STORE)
    (root / ".env").write_text("MONGO_ROOT_PASSWORD=pw\n", encoding="utf-8")
    config = yaml.safe_load((root / "config.yml").read_text(encoding="utf-8"))

    with pytest.raises(RuntimeError, match="holds no archive job") as caught:
        preflight_archive_rewrite(root, config, ["burst"])

    assert "`osprey build`" in str(caught.value)
    assert persisted_apply_time(config, root) is None


def test_a_session_history_with_no_plot_starts_no_job(tmp_path: Path) -> None:
    """A note and a data record state their own content; only a plot reads the model."""
    from osprey.simulation.apply import write_scenario_sessions

    root = _project(tmp_path)

    def job(request: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"a job was started for {request}")

    for path in write_scenario_sessions({}, root, ("nominal", "burst"), T0, archive_job=job):
        assert json.loads(path.read_text())["sessions"] == []


# -- a session plot, from a built project alone -------------------------------------------

PLOT_SESSIONS = [
    {
        "slug": "burst-review",
        "title": "Reviewing the burst",
        "when": {"days_ago": 1, "time": "12:00:00"},
        "parts": [
            {
                "title": "The burst",
                "turns": [
                    {
                        "prompt": "Plot the pressure around the burst.",
                        "at_offset_s": 0,
                        "channels": [PRESSURE],
                        "steps": [
                            {
                                "tool": {
                                    "server": "osprey_workspace",
                                    "name": "create_interactive_plot",
                                },
                                "input": {"title": "Pressure", "code": "save_artifact(fig)"},
                                "result": "Saved the interactive plot.",
                            },
                            {"answer": "The plot is in the gallery."},
                        ],
                        "artifacts": [
                            {
                                "slug": "pressure",
                                "form": "plot",
                                "title": "Pressure",
                                "source": "burst/plots/pressure.json",
                            }
                        ],
                    }
                ],
            }
        ],
    }
]


def test_a_declared_plot_is_rendered_with_no_store_and_nothing_running(tmp_path: Path) -> None:
    """A deployment with a plot in a session history and no stored archive: the
    job renders the plot from the render alone, opening no store."""
    from osprey.simulation.session_artifacts import (
        PLOT_DIV_ID,
        payloads_from_report,
        session_plots_request,
    )
    from tests._archive_job import in_process_archive_job

    root = tmp_path / "project"
    write_texture_view(
        root,
        {PRESSURE: {"start": 1e-9}},
        {
            "burst": {
                "archiver": [{"channel": PRESSURE, "events": [SPIKE]}],
                "sessions": PLOT_SESSIONS,
            }
        },
    )
    (root / "config.yml").write_text("{}\n", encoding="utf-8")
    job = in_process_archive_job(root, store=_no_store)

    report = job(session_plots_request(["nominal", "burst"], ["burst"], T0))

    plots = payloads_from_report(report)
    assert list(plots) == ["burst"]
    payload = plots["burst"][("burst-review", "pressure")]
    assert payload.artifact_type == "plot_html"
    assert PLOT_DIV_ID in payload.content.decode("utf-8")


# ---------------------------------------------------------------------------
# A knob the image's seed is older than
# ---------------------------------------------------------------------------


def test_a_knob_the_image_s_seed_lacks_is_dropped_at_its_default_and_refused_when_moved() -> None:
    from dataclasses import dataclass

    from osprey.simulation.archive_job import _knobs_this_seed_takes
    from osprey_connectors.simulation.archive import SeedKnobs

    @dataclass(frozen=True)
    class Older:
        retention_days: int = 30

    stated = {
        "retention_days": 7,
        "waveform_max_elements": 500_000,
        "waveform_oversize": "omit",
        "waveform_reduced_elements": None,
        "waveform_reduced_cadence_sec": None,
        "waveform_reduce_images": False,
    }

    assert _knobs_this_seed_takes(stated, Older) == {"retention_days": 7}
    assert _knobs_this_seed_takes(stated, SeedKnobs) == stated
    with pytest.raises(ValueError, match=r"va_archiver\.waveform_oversize.*osprey build"):
        _knobs_this_seed_takes({**stated, "waveform_oversize": "downsample"}, Older)
    with pytest.raises(
        ValueError, match=r"va_archiver\.waveform_reduced_cadence_sec.*osprey build"
    ):
        _knobs_this_seed_takes({**stated, "waveform_reduced_cadence_sec": 3600}, Older)
    with pytest.raises(ValueError, match=r"va_archiver\.waveform_reduced_elements.*osprey build"):
        _knobs_this_seed_takes({**stated, "waveform_reduced_elements": 16_000}, Older)
    with pytest.raises(ValueError, match=r"va_archiver\.waveform_reduce_images.*osprey build"):
        _knobs_this_seed_takes({**stated, "waveform_reduce_images": True}, Older)
