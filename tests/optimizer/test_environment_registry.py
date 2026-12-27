"""The registry serves environment files beside entry-point plugins."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from osprey_optimizer.environments.connector_env import ConnectorEnvironment
from osprey_optimizer.models.api import EnvironmentDetails
from osprey_optimizer.models.config import OptimizationConfig
from osprey_optimizer.models.enums import EnvironmentType
from osprey_optimizer.models.protocols import PVObservable, VariableMetadata
from osprey_optimizer.services import plugin_registry
from osprey_optimizer.services.plugin_registry import (
    EnvironmentRegistry,
    UnusableEnvironmentError,
)

ENV = """
name: {name}
variables:
  A:SP: {{min: 0, max: 1, step_size: 0.1}}
observables:
  obj: {{channel: OBJ}}
"""


@pytest.fixture
def envdir(tmp_path, monkeypatch):
    d = tmp_path / "environments"
    d.mkdir()
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(d))
    monkeypatch.delenv("OPTIMIZER_PLUGINS", raising=False)
    monkeypatch.delenv("OSPREY_STATE_DIR", raising=False)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [])
    EnvironmentRegistry.reset()
    yield d
    EnvironmentRegistry.reset()


def test_environment_files_are_listed_and_loaded(envdir: Path):
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    registry = EnvironmentRegistry()
    infos = registry.list_environments()
    assert [(i.name, i.source) for i in infos] == [("alpha", "file")]
    env = registry.load_environment("alpha", {"control_target": "va"})
    assert isinstance(env, ConnectorEnvironment)
    assert list(env.variables) == ["A:SP"]
    assert registry.get_environment_class("alpha") is ConnectorEnvironment


def _unusable(name: str) -> str:
    """The reason environment ``name`` is listed as unusable with, and refused with."""
    registry = EnvironmentRegistry()
    registry.discover_environments()  # does not raise
    infos = [i for i in registry.list_environments() if i.name == name]
    assert infos and not any(i.valid for i in infos)
    [reason] = {i.error for i in infos}
    assert reason
    env: Any = _MachinePlugin({})
    for use in (
        lambda: registry.load_environment(name, {}),
        lambda: registry.get_environment_class(name),
        lambda: registry.get_presets(name),
        lambda: registry.get_spec(name),
        lambda: registry.get_revision(name, env),
    ):
        with pytest.raises(UnusableEnvironmentError) as refused:
            use()
        assert reason in str(refused.value)
    return reason


def test_two_files_with_one_name_are_both_unusable(envdir: Path):
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    (envdir / "b.yaml").write_text(ENV.format(name="alpha"))
    (envdir / "c.yml").write_text(ENV.format(name="gamma"))
    reason = _unusable("alpha")
    assert str(envdir / "a.yml") in reason and str(envdir / "b.yaml") in reason
    infos = EnvironmentRegistry().list_environments()
    assert [(i.name, i.valid) for i in infos] == [
        ("alpha", False),
        ("alpha", False),
        ("gamma", True),
    ]
    assert EnvironmentRegistry().load_environment("gamma", {}).variables


def test_a_damaged_file_still_takes_the_name_it_declares(envdir: Path):
    """Else mending it would take the name away from the environment served under it."""
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    (envdir / "b.yml").write_text("name: alpha\nvariables: {}\n")
    infos = EnvironmentRegistry().list_environments()
    assert [(i.name, i.valid) for i in infos] == [("alpha", False)] * 2
    assert sorted("at least one knob" in (i.error or "") for i in infos) == [False, True]


def test_a_damaged_file_that_declares_no_name_takes_none(envdir: Path):
    (envdir / "alpha.yml").write_text("not a mapping")
    (envdir / "b.yml").write_text(ENV.format(name="alpha"))
    registry = EnvironmentRegistry()
    assert sorted((i.name, i.valid) for i in registry.list_environments()) == [
        ("alpha", False),
        ("alpha", True),
    ]
    assert list(registry.load_environment("alpha", {}).variables) == ["A:SP"]


def test_a_file_and_a_plugin_with_one_name_are_both_unusable(envdir: Path, monkeypatch):
    (envdir / "a.yml").write_text(ENV.format(name="plug"))
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [_plugin({})])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
    reason = _unusable("plug")
    assert "a plugin" in reason and str(envdir / "a.yml") in reason
    infos = EnvironmentRegistry().list_environments()
    assert [(i.source, i.valid) for i in infos] == [("file", False), ("plugin", False)]


def test_a_file_beside_a_plugin_not_enabled_is_no_clash(envdir: Path, monkeypatch):
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    plugin = type("EP", (), {"name": "alpha"})()
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [plugin])
    infos = EnvironmentRegistry().list_environments()
    assert [(i.name, i.source) for i in infos] == [("alpha", "file")]


@pytest.mark.parametrize(
    ("content", "match"),
    [
        pytest.param(b"name: bad\nvariables: {}\n", "at least one knob", id="a_broken_rule"),
        pytest.param(b"name: [", "not valid YAML", id="not_yaml"),
        pytest.param(b"\xff\xfe\x00", "not valid YAML", id="not_text"),
        pytest.param(b"", "does not hold a mapping", id="empty"),
        pytest.param(b"[" * 10_000, "recursion", id="nested_too_deep"),
        pytest.param(b"#" * (256 * 1024 + 1), "larger than", id="too_large"),
        pytest.param(None, "Is a directory", id="a_directory"),
    ],
)
def test_a_damaged_file_is_listed_with_its_reason_and_hides_no_other(
    envdir: Path, caplog, content: bytes | None, match: str
):
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    bad = envdir / "bad.yml"
    if content is None:
        bad.mkdir()
    else:
        bad.write_bytes(content)
    reason = _unusable("bad")
    assert str(bad) in reason and match in reason
    assert "\n" not in reason
    assert f"Environment bad (bad) is unusable: {reason}" in caplog.text
    assert EnvironmentRegistry().load_environment("alpha", {}).variables


def test_no_directory_means_no_file_environments(envdir: Path, monkeypatch):
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(envdir / "missing"))
    assert EnvironmentRegistry().list_environments() == []


@pytest.mark.usefixtures("envdir")
def test_unknown_name_is_a_key_error():
    with pytest.raises(KeyError):
        EnvironmentRegistry().load_environment("nope", {})


PRESETS = """
presets:
  narrow:
    description: A within a tenth of its range
    variables: [A:SP]
    variable_overrides:
      A:SP: {window_fraction: 0.1}
    algorithm: upper_confidence_bound
    n_iterations: 15
    objective_name: obj
"""


def test_a_file_offers_its_presets(envdir: Path):
    (envdir / "a.yml").write_text(ENV.format(name="alpha") + PRESETS)
    presets = EnvironmentRegistry().get_presets("alpha")
    assert list(presets) == ["narrow"]
    assert presets["narrow"].variables == ["A:SP"]
    assert presets["narrow"].variable_overrides["A:SP"].window_fraction == 0.1


def test_a_file_without_presets_offers_none(envdir: Path):
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    assert EnvironmentRegistry().get_presets("alpha") == {}


@pytest.mark.parametrize(
    ("preset", "match"),
    [
        pytest.param("{variables: [B:SP]}", "unknown variable", id="unknown_variable"),
        pytest.param(
            "{variable_overrides: {B:SP: {window_abs: 1}}}",
            "unknown variable",
            id="unknown_override",
        ),
        pytest.param(
            "{objective_name: nope}", "not a selectable observable", id="unknown_objective"
        ),
        pytest.param(
            "{variables: [A:SP], variable_overrides: {C:SP: {window_abs: 1}}}",
            "leaves out",
            id="override_outside_its_variables",
        ),
    ],
)
def test_a_file_whose_preset_names_what_it_lacks_is_unusable(envdir: Path, preset: str, match: str):
    (envdir / "a.yml").write_text(ENV.format(name="alpha") + f"presets:\n  p: {preset}\n")
    assert match in _unusable("alpha")


def _plugin(presets):
    """An entry point named ``plug`` whose class offers ``presets``."""
    members = dict.fromkeys(plugin_registry._REQUIRED_PROTOCOL_MEMBERS)
    cls = type("Plugin", (), {**members, "PRESETS": presets})
    return type("EP", (), {"name": "plug", "load": staticmethod(lambda: cls)})()


@pytest.mark.usefixtures("envdir")
def test_a_plugin_offers_presets_from_its_class(monkeypatch):
    plugin = _plugin({"quick": {"variables": ["x"], "n_iterations": 5}})
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [plugin])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
    presets = EnvironmentRegistry().get_presets("plug")
    assert presets["quick"].variables == ["x"]
    assert presets["quick"].n_iterations == 5


@pytest.mark.usefixtures("envdir")
def test_a_plugin_with_a_bad_preset_is_refused(monkeypatch):
    plugin = _plugin({"q": {"n_iterations": 0}})
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [plugin])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
    with pytest.raises(ValueError, match="invalid preset"):
        EnvironmentRegistry().get_presets("plug")


@pytest.mark.usefixtures("envdir")
def test_presets_of_an_unknown_environment_is_a_key_error():
    with pytest.raises(KeyError):
        EnvironmentRegistry().get_presets("nope")


@pytest.mark.usefixtures("envdir")
@pytest.mark.parametrize("configured", [None, "", " , "])
def test_no_plugin_is_loaded_unless_enabled(monkeypatch, caplog, configured):
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [_plugin({})])
    if configured is not None:
        monkeypatch.setenv("OPTIMIZER_PLUGINS", configured)
    with caplog.at_level("INFO", logger=plugin_registry.__name__):
        assert EnvironmentRegistry().list_environments() == []
    assert "not named in OPTIMIZER_PLUGINS: ['plug']" in caplog.text
    with pytest.raises(KeyError):
        EnvironmentRegistry().load_environment("plug", {})


@pytest.mark.usefixtures("envdir")
def test_an_enabled_plugin_is_listed_and_loaded(monkeypatch):
    plugin = _plugin({})
    other = type("EP", (), {"name": "other"})()
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [plugin, other])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", " plug ,")
    registry = EnvironmentRegistry()
    assert [(i.name, i.source) for i in registry.list_environments()] == [("plug", "plugin")]
    assert registry.get_environment_class("plug") is plugin.load()


@pytest.mark.usefixtures("envdir")
def test_an_enabled_plugin_not_installed_is_unusable(monkeypatch):
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [_plugin({})])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug,ghost")
    assert "no installed package provides it" in _unusable("ghost")
    infos = EnvironmentRegistry().list_environments()
    assert [(i.name, i.valid) for i in infos] == [("ghost", False), ("plug", True)]


@pytest.mark.usefixtures("envdir")
def test_a_plugin_that_does_not_load_is_unusable(monkeypatch):
    def fail():
        raise ImportError("no module named magnets")

    broken = SimpleNamespace(name="broken", load=fail)
    empty = SimpleNamespace(name="empty", load=lambda: object)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [broken, empty])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "broken,empty")
    registry = EnvironmentRegistry()
    registry.discover_environments()
    infos = registry.list_environments()
    assert [(i.name, i.valid) for i in infos] == [("broken", False), ("empty", False)]
    assert "no module named magnets" in (infos[0].error or "")
    assert "does not implement EnvironmentProtocol" in (infos[1].error or "")


@pytest.mark.usefixtures("envdir")
def test_a_plugin_that_breaks_a_content_rule_does_not_load(monkeypatch):
    cls = type("Plugin", (_MachinePlugin,), {"variables": {"a": _knob(), "b": _knob()}})
    ep = SimpleNamespace(name="plug", load=lambda: cls)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [ep])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
    with pytest.raises(UnusableEnvironmentError, match="write the same setpoint"):
        EnvironmentRegistry().load_environment("plug", {})


def _file_revision(envdir: Path, content: bytes) -> str:
    """The revision of environment ``alpha`` served from a file holding ``content``."""
    (envdir / "a.yml").write_bytes(content)
    EnvironmentRegistry.reset()
    registry = EnvironmentRegistry()
    [info] = registry.list_environments()
    assert info.revision is not None
    env = registry.load_environment("alpha", {})
    assert registry.get_revision("alpha", env) == info.revision
    return info.revision


def test_equal_content_has_equal_revisions(envdir: Path, tmp_path: Path, monkeypatch):
    content = ENV.format(name="alpha").encode()
    first = _file_revision(envdir, content)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("OPTIMIZER_ENVIRONMENTS_DIR", str(elsewhere))
    assert _file_revision(elsewhere, content) == first


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(b"max: 1", b"max: 2", id="range"),
        pytest.param(b"channel: OBJ", b"channel: OBK", id="channel"),
        pytest.param(b"# a", b"# b", id="comment"),
    ],
)
def test_one_changed_byte_changes_the_revision(envdir: Path, old: bytes, new: bytes):
    content = ENV.format(name="alpha").encode() + b"# a\n"
    changed = content.replace(old, new)
    assert sum(a != b for a, b in zip(content, changed, strict=True)) == 1
    assert _file_revision(envdir, changed) != _file_revision(envdir, content)


def test_a_loaded_environment_keeps_the_revision_of_what_it_was_read_from(envdir: Path):
    path = envdir / "a.yml"
    path.write_text(ENV.format(name="alpha"))
    registry = EnvironmentRegistry()
    [before] = registry.list_environments()
    env = registry.load_environment("alpha", {})
    path.write_text(ENV.format(name="alpha").replace("max: 1", "max: 2"))
    EnvironmentRegistry.reset()
    [after] = registry.list_environments()
    assert registry.get_revision("alpha", env) == before.revision != after.revision


def _knob(**changes) -> VariableMetadata:
    knob = {"min_value": 0, "max_value": 1, "setpoint_pv": "A:SP", "readback_pv": "A:RB"}
    return VariableMetadata.model_validate({**knob, **changes})


class _MachinePlugin:
    """A plugin whose knob range follows the configuration it is built from."""

    PRESETS = {"quick": {"variables": ["a"], "n_iterations": 5}}
    environment_type = EnvironmentType.PRODUCTION
    variables = {"a": _knob(), "b": _knob(setpoint_pv="B:SP")}
    observables = {"obj": PVObservable(readback_pv="OBJ")}
    default_objective = "obj"
    available_objectives = ["obj"]
    get_variables = get_setpoints = set_variables = None

    def __init__(self, config):
        if "top" in config:
            self.variables = {**self.variables, "a": _knob(max_value=config["top"])}


def _plugin_revision(monkeypatch, *, config=None, version: str | None = "1.0", **changes) -> str:
    """The revision of a plugin, with class attributes ``changes`` replaced."""
    cls = type("Plugin", (_MachinePlugin,), changes)
    dist = None if version is None else SimpleNamespace(version=version)
    ep = SimpleNamespace(name="plug", load=lambda: cls, dist=dist)
    monkeypatch.setattr(plugin_registry, "entry_points", lambda group: [ep])
    monkeypatch.setenv("OPTIMIZER_PLUGINS", "plug")
    EnvironmentRegistry.reset()
    registry = EnvironmentRegistry()
    return registry.get_revision("plug", registry.load_environment("plug", config or {}))


@pytest.mark.usefixtures("envdir")
def test_equal_plugins_have_equal_revisions(monkeypatch):
    revision = _plugin_revision(monkeypatch)
    reordered = dict(reversed(_MachinePlugin.variables.items()))
    assert _plugin_revision(monkeypatch) == revision
    assert _plugin_revision(monkeypatch, variables=reordered) == revision


@pytest.mark.usefixtures("envdir")
@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"variables": {**_MachinePlugin.variables, "a": knob}}, id=id_)
        for id_, knob in {
            "range": _knob(max_value=2),
            "setpoint_channel": _knob(setpoint_pv="C:SP"),
            "readback_channel": _knob(readback_pv="C:RB"),
        }.items()
    ]
    + [
        pytest.param({"variables": {"a": _knob()}}, id="knob_removed"),
        pytest.param({"observables": {"obj": PVObservable(readback_pv="OTHER")}}, id="measurement"),
        pytest.param({"PRESETS": {"quick": {"variables": ["b"]}}}, id="preset"),
        pytest.param({"version": "1.1"}, id="package_version"),
        pytest.param({"version": None}, id="no_package_version"),
        pytest.param({"config": {"top": 3}}, id="range_from_the_configuration"),
    ],
)
def test_a_changed_plugin_has_another_revision(monkeypatch, change):
    assert _plugin_revision(monkeypatch, **change) != _plugin_revision(monkeypatch)


def test_the_list_gives_every_id_and_no_revision_for_a_plugin(envdir: Path, monkeypatch):
    """A plugin's revision depends on the configuration a draft names, so the list has none."""
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    _plugin_revision(monkeypatch)
    alpha, plug = EnvironmentRegistry().list_environments()
    assert (alpha.id, plug.id) == ("alpha", "plug")
    assert alpha.revision is not None
    assert plug.revision is None


def test_the_details_carry_the_id_and_revision_of_the_list(envdir: Path):
    (envdir / "a.yml").write_text(ENV.format(name="alpha"))
    registry = EnvironmentRegistry()
    [info] = registry.list_environments()
    details = EnvironmentDetails.from_environment(
        "alpha", registry.load_environment("alpha", {}), info
    )
    assert (details.id, details.revision) == ("alpha", info.revision)


@pytest.mark.usefixtures("envdir")
def test_the_revision_of_an_unknown_environment_is_a_key_error():
    env: Any = _MachinePlugin({})
    with pytest.raises(KeyError):
        EnvironmentRegistry().get_revision("nope", env)


def test_a_draft_records_the_environment_it_was_made_from():
    config = OptimizationConfig(environment_name="alpha")
    assert (config.environment_id, config.environment_revision) == (None, None)
    config.environment_id, config.environment_revision = "alpha", "abc"
    stored = OptimizationConfig.model_validate_json(config.model_dump_json())
    assert (stored.environment_id, stored.environment_revision) == ("alpha", "abc")
