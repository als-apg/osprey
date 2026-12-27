"""The store of environments made in the panel."""

import fcntl
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from osprey_optimizer.environments.spec import EnvironmentFile
from osprey_optimizer.models.enums import EnvironmentType
from osprey_optimizer.models.protocols import (
    CompositeObservable,
    PVObservable,
    ReducedObservable,
    VariableMetadata,
)
from osprey_optimizer.services import environment_store, plugin_registry
from osprey_optimizer.services.environment_store import (
    EnvironmentChangedError,
    EnvironmentStore,
    StoreUnavailableError,
)
from osprey_optimizer.services.plugin_registry import (
    EnvironmentRegistry,
    UnusableEnvironmentError,
)

NO_ID = "0" * 32


def _content(name: str = "alpha", *, top: float = 1.0, **changes: Any) -> EnvironmentFile:
    return EnvironmentFile.model_validate(
        {
            "name": name,
            "variables": {"A:SP": {"min": 0, "max": top, "step_size": 0.1}},
            "observables": {"obj": {"channel": "OBJ"}},
            **changes,
        }
    )


def _write(path: Path, content: EnvironmentFile) -> None:
    path.write_text(yaml.safe_dump(content.model_dump(mode="json", exclude_unset=True)))


@pytest.fixture
def state(tmp_path: Path, monkeypatch) -> Path:
    path = tmp_path / "state"
    path.mkdir()
    monkeypatch.setenv("OSPREY_STATE_DIR", str(path))
    return path


@pytest.fixture
def envdir(tmp_path: Path, monkeypatch):
    path = tmp_path / "configured"
    path.mkdir()
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(path))
    monkeypatch.delenv("OPTIMIZER_PLUGINS", raising=False)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [])
    EnvironmentRegistry.reset()
    yield path
    EnvironmentRegistry.reset()


@pytest.fixture
def registry(state: Path, envdir: Path) -> EnvironmentRegistry:  # noqa: ARG001
    return EnvironmentRegistry()


@pytest.fixture
def store(registry: EnvironmentRegistry) -> EnvironmentStore:
    return EnvironmentStore(registry)


def _stored_files(state: Path) -> list[Path]:
    return sorted((state / "environments").glob("*.yml"))


def _record(state: Path) -> list[dict[str, Any]]:
    path = state / "environments" / "record.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


# -- create ---------------------------------------------------------------


def test_a_created_environment_is_listed_and_loaded_at_once(store, registry, state):
    assert registry.list_environments() == []
    created = store.create(_content(display_name="Alpha"), login="ann")
    assert (created.name, created.display_name) == ("alpha", "Alpha")
    assert (created.source, created.valid) == ("stored", True)
    assert created.id != "alpha"
    assert registry.list_environments() == [created]
    [path] = _stored_files(state)
    assert path.stem == created.id
    assert created.revision == hashlib.sha256(path.read_bytes()).hexdigest()

    # What a job worker sees: another registry, which finds the store by itself.
    env = EnvironmentRegistry().load_environment("alpha", {})
    assert env.variables["A:SP"].max_value == 1.0
    assert registry.get_revision("alpha", env) == created.revision


def test_the_whole_content_survives_the_file(store, registry):
    content = _content(
        description="µm: 'quoted'\n# not a comment",
        settle_seconds=1e-05,
        observables={
            "rms": {"reduce": "rms", "channels": ["BPM:{01..03}:X"], "direction": "MINIMIZE"}
        },
        presets={"p": {"variable_overrides": {"A:SP": {"window_abs": 0.5}}, "n_iterations": 3}},
    )
    created = store.create(content, login="ann")
    assert registry.get_spec("alpha") == content
    assert store.read(created.id).spec == content
    assert list(registry.get_presets("alpha")) == ["p"]


@pytest.mark.parametrize("origin", ["stored", "file", "plugin", "damaged file"])
def test_a_name_in_use_is_refused(store, state, envdir, monkeypatch, origin):
    match origin:
        case "stored":
            store.create(_content(), login="ann")
        case "file":
            _write(envdir / "a.yml", _content())
        case "plugin":
            monkeypatch.setenv("OPTIMIZER_PLUGINS", "alpha")
        case "damaged file":
            (envdir / "a.yml").write_text("name: alpha\n")
    files, record = _stored_files(state), _record(state)
    with pytest.raises(ValueError, match="'alpha' is already used"):
        store.create(_content(), login="bob")
    assert (_stored_files(state), _record(state)) == (files, record)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        pytest.param({"description": "x" * 300_000}, "larger than", id="too_large"),
        pytest.param({"name": "no spaces"}, "name: ", id="name"),
        pytest.param({"variables": {}}, "at least one knob", id="no_knob"),
    ],
)
def test_content_that_would_not_load_again_is_not_stored(store, state, change, match):
    """Also when it did not come through the model's own validation."""
    with pytest.raises(ValueError, match=match):
        store.create(_content().model_copy(update=change), login="ann")
    assert not (state / "environments").exists()


@pytest.mark.parametrize("login", ["", "  "])
def test_a_change_without_a_login_is_refused(store, state, login):
    with pytest.raises(ValueError, match="login"):
        store.create(_content(), login=login)
    created = store.create(_content(), login="ann")
    with pytest.raises(ValueError, match="login"):
        store.change(created.id, _content(top=2), revision=created.revision, login=login)
    with pytest.raises(ValueError, match="login"):
        store.delete(created.id, revision=created.revision, login=login)
    assert [entry["login"] for entry in _record(state)] == ["ann"]


@pytest.mark.parametrize("configured", [None, "", "relative/state", "missing"])
def test_without_a_state_directory_nothing_is_stored(
    store, registry, envdir, tmp_path, monkeypatch, configured
):
    _write(envdir / "a.yml", _content("filed"))
    if configured is None:
        monkeypatch.delenv("OSPREY_STATE_DIR")
    else:
        value = str(tmp_path / "missing") if configured == "missing" else configured
        monkeypatch.setenv("OSPREY_STATE_DIR", value)
    assert [i.name for i in registry.list_environments()] == ["filed"]
    with pytest.raises(StoreUnavailableError, match="state directory|OSPREY_STATE_DIR"):
        store.create(_content(), login="ann")
    assert not (tmp_path / "missing").exists()


# -- change and delete ----------------------------------------------------


def test_a_change_keeps_the_id_and_gives_a_new_revision(store, registry):
    created = store.create(_content(), login="ann")
    changed = store.change(
        created.id, _content("beta", top=2), revision=created.revision, login="bob"
    )
    assert (changed.id, changed.name) == (created.id, "beta")
    assert changed.revision != created.revision
    assert registry.list_environments() == [changed]
    assert registry.load_environment("beta", {}).variables["A:SP"].max_value == 2.0


def test_an_environment_changed_since_it_was_opened_is_left_alone(store, registry):
    created = store.create(_content(), login="ann")
    changed = store.change(created.id, _content(top=2), revision=created.revision, login="bob")
    with pytest.raises(EnvironmentChangedError):
        store.change(created.id, _content(top=3), revision=created.revision, login="ann")
    with pytest.raises(EnvironmentChangedError):
        store.delete(created.id, revision=created.revision, login="ann")
    assert registry.list_environments() == [changed]


def test_a_rename_onto_a_name_in_use_is_refused(store):
    store.create(_content("beta"), login="ann")
    created = store.create(_content(), login="ann")
    with pytest.raises(ValueError, match="'beta' is already used by a stored environment"):
        store.change(created.id, _content("beta"), revision=created.revision, login="ann")


def test_a_deleted_environment_is_gone_and_its_name_is_free(store, registry):
    created = store.create(_content(), login="ann")
    store.delete(created.id, revision=created.revision, login="ann")
    assert registry.list_environments() == []
    again = store.create(_content(), login="ann")
    assert again.id != created.id


def test_only_a_stored_environment_is_changed_or_deleted(store, envdir, state):
    _write(envdir / "a.yml", _content("filed"))
    store.create(_content(), login="ann")
    (state / "outside.yml").write_text("name: outside\n")
    for environment_id in (NO_ID, "filed", "alpha", "../outside", "record", ""):
        with pytest.raises(KeyError):
            store.read(environment_id)
        with pytest.raises(KeyError):
            store.change(environment_id, _content("x"), revision=None, login="ann")
        with pytest.raises(KeyError):
            store.delete(environment_id, revision=None, login="ann")
    assert (envdir / "a.yml").exists() and (state / "outside.yml").exists()


# -- the record -----------------------------------------------------------


def test_every_change_is_recorded_with_who_when_and_what(store, state):
    created = store.create(_content(), login="ann")
    changed = store.change(created.id, _content(top=2), revision=created.revision, login="bob")
    store.delete(created.id, revision=changed.revision, login="cid")

    record = _record(state)
    assert [(e["action"], e["login"], e["id"], e["revision"]) for e in record] == [
        ("create", "ann", created.id, created.revision),
        ("change", "bob", created.id, changed.revision),
        ("delete", "cid", created.id, changed.revision),
    ]
    for entry in record:
        assert datetime.fromisoformat(entry["time"]).tzinfo is not None
        assert hashlib.sha256(entry["content"].encode()).hexdigest() == entry["revision"]
    tops = [yaml.safe_load(e["content"])["variables"]["A:SP"]["max"] for e in record]
    assert tops == [1.0, 2.0, 2.0]


def test_a_change_that_fails_is_not_on_record(store, registry, state, monkeypatch):
    created = store.create(_content(), login="ann")
    record = _record(state)

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(environment_store, "atomic_replace", full)
    with pytest.raises(StoreUnavailableError, match="No space left"):
        store.change(created.id, _content(top=2), revision=created.revision, login="bob")
    with pytest.raises(StoreUnavailableError, match="No space left"):
        store.create(_content("beta"), login="bob")
    assert _record(state) == record
    assert registry.list_environments() == [created]


def test_no_change_is_made_when_it_cannot_be_recorded(store, registry, state):
    (state / "environments" / "record.jsonl").mkdir(parents=True)
    with pytest.raises(StoreUnavailableError):
        store.create(_content(), login="ann")
    assert registry.list_environments() == []


def test_a_line_cut_short_by_a_crash_does_not_spoil_the_next(store, state):
    store.create(_content(), login="ann")
    path = state / "environments" / "record.jsonl"
    with path.open("a") as record:
        record.write('{"time": "20')
    store.create(_content("beta"), login="bob")
    first, cut, last = path.read_text().splitlines()
    assert (json.loads(first)["login"], cut, json.loads(last)["login"]) == (
        "ann",
        '{"time": "20',
        "bob",
    )


# -- one change at a time -------------------------------------------------


def test_of_two_changes_at_once_one_is_refused(store, registry, state):
    created = store.create(_content(), login="ann")
    start = threading.Barrier(8)

    def change(top: int) -> str:
        start.wait()
        try:
            store.change(created.id, _content(top=top), revision=created.revision, login="ann")
        except EnvironmentChangedError:
            return "refused"
        return "changed"

    with ThreadPoolExecutor(8) as pool:
        outcomes = list(pool.map(change, range(2, 10)))
    assert sorted(outcomes) == ["changed"] + ["refused"] * 7
    [info] = registry.list_environments()
    assert [e["revision"] for e in _record(state)] == [created.revision, info.revision]


def test_a_name_is_given_once_when_two_ask_at_once(store, registry):
    start = threading.Barrier(8)

    def create(_: int) -> bool:
        start.wait()
        try:
            store.create(_content(), login="ann")
        except ValueError:
            return False
        return True

    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(create, range(8))) == 1
    assert len(registry.list_environments()) == 1


def test_a_writer_that_never_ends_refuses_the_next_instead_of_hanging_it(
    store, registry, state, monkeypatch
):
    created = store.create(_content(), login="ann")
    monkeypatch.setattr(environment_store, "_LOCK_TIMEOUT_S", 0.05)
    with (state / "environments" / ".lock").open() as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert registry.list_environments() == [created]
        with pytest.raises(StoreUnavailableError, match="does not finish"):
            store.create(_content("beta"), login="ann")
    store.create(_content("beta"), login="ann")


# -- unusable entries -----------------------------------------------------


@pytest.mark.parametrize("damaged", [False, True], ids=["file", "damaged_file"])
def test_a_stored_environment_gives_way_to_a_later_file_of_its_name(
    store, registry, envdir, damaged
):
    clashing = store.create(_content(), login="ann")
    store.create(_content("beta"), login="ann")
    path = envdir / "later.yml"
    if damaged:
        path.write_text("name: alpha\n")
    else:
        _write(path, _content(top=5))
    EnvironmentRegistry.reset()  # the service starts again

    registry.discover_environments()
    infos = {(i.source, i.name): i for i in registry.list_environments()}
    unusable = infos["stored", "alpha"]
    assert (unusable.id, unusable.valid) == (clashing.id, False)
    assert unusable.error == f"the name 'alpha' is used by {path}"
    assert infos["file", "alpha"].valid is not damaged
    assert infos["stored", "beta"].valid
    assert registry.load_environment("beta", {}).variables
    if damaged:
        with pytest.raises(UnusableEnvironmentError):
            registry.load_environment("alpha", {})
    else:
        assert registry.load_environment("alpha", {}).variables["A:SP"].max_value == 5.0

    # An admin gets out of it with a new name.
    with pytest.raises(ValueError, match="already used by a file environment"):
        store.change(clashing.id, _content(), revision=unusable.revision, login="ann")
    renamed = store.change(clashing.id, _content("gamma"), revision=unusable.revision, login="ann")
    assert renamed.valid


def test_a_stored_environment_gives_way_to_a_plugin(store, registry, monkeypatch):
    store.create(_content("plug"), login="ann")
    _enable_plugin(monkeypatch)
    infos = {i.source: i for i in registry.list_environments()}
    assert infos["plugin"].valid
    assert infos["stored"].error == "the name 'plug' is used by a plugin"
    assert isinstance(registry.load_environment("plug", {}), _Plugin)


def test_a_damaged_stored_environment_hides_no_other(store, registry, state):
    damaged = store.create(_content(), login="ann")
    store.create(_content("beta"), login="ann")
    path = state / "environments" / f"{damaged.id}.yml"
    path.write_bytes(b"\xff\xfe\x00")
    registry.discover_environments()
    infos = {i.id: i for i in registry.list_environments()}
    found = infos[damaged.id]
    assert (found.name, found.valid) == (damaged.id, False)
    assert str(path) in (found.error or "")
    assert registry.load_environment("beta", {}).variables

    store.delete(damaged.id, revision=found.revision, login="ann")
    assert [i.name for i in registry.list_environments()] == ["beta"]
    assert _record(state)[-1]["revision"] == found.revision


def test_two_stored_environments_with_one_name_are_both_unusable(store, registry, state):
    """Only a file put there by hand makes this."""
    created = store.create(_content(), login="ann")
    _write(state / "environments" / f"{NO_ID}.yml", _content())
    infos = registry.list_environments()
    assert [i.valid for i in infos] == [False, False]
    assert all(created.id in (i.error or "") and NO_ID in (i.error or "") for i in infos)


def test_other_files_in_the_store_are_not_environments(store, registry, state):
    created = store.create(_content(), login="ann")
    for name in ("notes.yml", f".{created.id}.yml.x1.tmp", f"{NO_ID}.yaml"):
        _write(state / "environments" / name, _content("other"))
    assert registry.list_environments() == [created]


def test_the_service_starts_and_serves_beside_unusable_environments(store, envdir):
    pytest.importorskip("fastapi")
    pytest.importorskip("xopt")
    from fastapi.testclient import TestClient

    from osprey_optimizer.api import main

    store.create(_content(), login="ann")
    store.create(_content("beta"), login="ann")
    _write(envdir / "later.yml", _content())
    (envdir / "damaged.yml").write_text("name: [")
    EnvironmentRegistry.reset()
    with (
        patch.object(main, "ping_redis"),
        patch.object(main, "JobTracker"),
        patch.object(main, "stop_launched_jobs"),
        TestClient(main.app) as client,
    ):
        listed = client.get("/environments")
        assert listed.status_code == 200
        assert [(e["name"], e["source"], e["valid"]) for e in listed.json()] == [
            ("alpha", "file", True),
            ("alpha", "stored", False),
            ("beta", "stored", True),
            ("damaged", "file", False),
        ]
        assert isinstance(main.app.state.environment_store, EnvironmentStore)


# -- copy -----------------------------------------------------------------


class _Plugin:
    environment_type = EnvironmentType.PRODUCTION
    variables = {
        "quad": VariableMetadata(
            min_value=-1,
            max_value=2,
            step_size=0.5,
            max_step=1.5,
            units="A",
            setpoint_pv="Q:SP",
            readback_pv="Q:RB",
        )
    }
    observables: dict[str, Any] = {
        "charge": PVObservable(readback_pv="Q", units="nC", min_value=0, target_value=1.5),
        "orbit": ReducedObservable(reduce="rms", channels=["B:1", "B:2"]),
    }
    default_objective = "orbit"
    available_objectives = ["charge", "orbit"]
    get_variables = get_setpoints = set_variables = None
    PRESETS: dict[str, Any] = {
        "quick": {"n_iterations": 5},
        "not a name": {"n_iterations": 5},
    }

    def __init__(self, config: dict[str, Any]) -> None:
        pass


def _enable_plugin(monkeypatch, **changes: Any) -> None:
    cls = type("Plugin", (_Plugin,), changes)
    ep = SimpleNamespace(name="plug", load=lambda: cls, dist=None)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [ep])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
    EnvironmentRegistry.reset()


@pytest.mark.parametrize("origin", ["file", "stored"])
def test_a_copy_of_a_file_is_its_content(store, registry, envdir, origin):
    content = _content(description="the source", settle_seconds=2)
    if origin == "file":
        _write(envdir / "a.yml", content)
    else:
        store.create(content, login="ann")
    copy = store.copy("alpha", "beta", login="bob")
    assert copy.left_out == []
    assert (copy.environment.name, copy.environment.source) == ("beta", "stored")
    assert registry.get_spec("beta") == content.model_copy(update={"name": "beta"})
    assert registry.get_spec("alpha") == content


def test_a_copy_of_a_plugin_names_what_did_not_come_with_it(store, registry, monkeypatch):
    _enable_plugin(monkeypatch)
    copy = store.copy("plug", "mine", login="ann")
    left_out = "\n".join(copy.left_out)
    for part in (
        "machine checks",
        "own way to write knobs",
        "largest step of knob 'quad' (1.5)",
        "expected range of measurement 'charge'",
        "preset 'not a name'",
    ):
        assert part in left_out
    assert len(copy.left_out) == 5

    env = registry.load_environment("mine", {})
    quad = _Plugin.variables["quad"].model_copy(update={"max_step": None})
    assert env.variables == {"quad": quad}
    charge = _Plugin.observables["charge"].model_copy(update={"min_value": None})
    assert env.observables == {**_Plugin.observables, "charge": charge}
    assert env.default_objective == "orbit"
    assert list(registry.get_presets("mine")) == ["quick"]


def test_a_plugin_with_a_computed_measurement_is_not_copied(store, state, monkeypatch):
    ratio = CompositeObservable(source_observables=["charge", "orbit"])
    _enable_plugin(monkeypatch, observables={**_Plugin.observables, "ratio": ratio})
    with pytest.raises(ValueError, match="measurement 'ratio'"):
        store.copy("plug", "mine", login="ann")
    assert _record(state) == []


def test_a_plugin_that_cannot_be_built_is_refused_with_its_reason(store, monkeypatch):
    def __init__(self, config):
        self.target = config["control_target"]

    _enable_plugin(monkeypatch, __init__=__init__)
    with pytest.raises(ValueError, match="does not load: .*control_target"):
        store.copy("plug", "mine", login="ann")


def test_a_copy_needs_a_usable_source_and_a_free_name(store, envdir):
    _write(envdir / "a.yml", _content())
    (envdir / "b.yml").write_text("name: broken\n")
    with pytest.raises(KeyError):
        store.copy("nope", "beta", login="ann")
    with pytest.raises(UnusableEnvironmentError):
        store.copy("broken", "beta", login="ann")
    with pytest.raises(ValueError, match="'alpha' is already used"):
        store.copy("alpha", "alpha", login="ann")
