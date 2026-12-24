"""The deployment's choices: which decks, which engine computes each, which analyses run.

Read from the application's config (``apps.lattice.config`` in the profile)::

    deadline_s: 300            # one analysis's bound, unless the analysis names its own
    max_workers: 2             # analyses computed at once
    precompute: false          # true computes every offered analysis at startup
    engines:                   # the facility's own engines, beside pyat and elegant
      aps-elegant:
        command: [python, /aps/engine/aps_elegant.py]   # a read-only mount of the deployment's
        analyses: [optics, da, lma]     # omit: every analysis
        version: "3"                    # change it to drop the engine's cached results
        runtime: {mpi_ranks: 16}        # how it runs; not part of a result's key
      elegant:                          # a shipped engine takes a runtime block alone
        runtime: {nice: 10}
    models:
      - name: booster
        label: Booster
        deck: lattices/booster.lte         # absolute, or relative to the deployment's root
        engine: pyat
        engine_settings: {bend_pass: ExactSectorBendPass, dp_step: 1.0e-5}
        energies_gev: [0.425, 3.0, 6.0]
        analyses: {lma: {enabled: false}}   # this model's overrides of the block below
    analyses:
      da: {settings: {nturns: 128, n_angles: 9, n_bisect: 8}, deadline_s: 1200}

With no ``models`` the deployment's simulator decks are offered, computed by pyAT.

Every model the simulator serves on a path that does not close (its facts say
``periodic: false``), whatever its engine, is offered as a *served* model, beside a
``models`` block or without one: it has no deck engine and no energies, and offers
the served analyses its wiring serves. A ``models`` entry may not take a simulated
model's name, nor name the deck of a facility model whose path does not close.

Every name above is a deck analysis: the served ones (read from what the simulator
serves for a single-pass model) are no engine's to compute and no ``analyses`` block's
to configure.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lattice_app.catalog import ANALYSES, DECK, SERVED, Analysis

#: One analysis's bound in seconds when the config names none.
DEFAULT_DEADLINE_S = 300.0
#: Analyses computed at once when the config names no ``max_workers``.
DEFAULT_MAX_WORKERS = 2


@dataclass(frozen=True)
class Engine:
    """What computes an analysis: a command run as ``<command> <job.json> <out.json>``.

    Attributes:
        name: The engine's name in ``models[].engine``.
        command: The command's leading arguments.
        analyses: The analyses it computes; ``None`` for every one.
        version: Part of every cached result's key: a new version recomputes.
        runtime: Handed to the engine as ``engine_runtime`` and kept out of every
            result's key: how it runs (ranks, niceness), never what it computes.
    """

    name: str
    command: tuple[str, ...]
    analyses: frozenset[str] | None = None
    version: str = "1"
    runtime: Mapping[str, Any] = field(default_factory=dict)


#: The engines the application carries.
BUILTIN_ENGINES: dict[str, Engine] = {
    "pyat": Engine("pyat", (sys.executable, "-m", "lattice_app.engines.pyat"), version="2"),
    "elegant": Engine(
        "elegant",
        (sys.executable, "-m", "lattice_app.engines.elegant"),
        frozenset({"optics", "chromaticity", "da", "lma"}),
    ),
}


@dataclass(frozen=True)
class Setup:
    """How one analysis runs on one model."""

    enabled: bool
    settings: Mapping[str, Any]
    deadline_s: float


@dataclass(frozen=True)
class Model:
    """One deck the panel offers.

    Attributes:
        name: The model's key in routes and tools.
        label: What the panel calls it.
        deck: The deck file.
        engine: What computes its analyses.
        engine_settings: Handed to the engine unread.
        energies_gev: The energies the panel offers, the first the default; empty when
            the deck states its own.
        setups: Each analysis's setup on this model.
        served: Whether the model is read from what the simulator serves rather than
            computed from its deck; a simulated model offers served analyses only, a deck
            model deck analyses only. A simulated model's engine is the simulator's,
            named and with no command; its setups are the served analyses its
            wiring serves.
        served_quantities: What a simulated model's wiring serves, one facts
            ``served_quantities`` entry per output or monitor channel; empty for a
            deck model.
    """

    name: str
    label: str
    deck: Path
    engine: Engine
    engine_settings: Mapping[str, Any]
    energies_gev: tuple[float, ...]
    setups: Mapping[str, Setup]
    served: bool = False
    served_quantities: tuple[Mapping[str, Any], ...] = ()

    def offered(self) -> list[str]:
        """The analyses this model runs: of its source, enabled, and computed by its engine."""
        source = SERVED if self.served else DECK
        supported = None if self.served else self.engine.analyses
        return [
            name
            for name, setup in self.setups.items()
            if name in ANALYSES
            and ANALYSES[name].source == source
            and setup.enabled
            and (supported is None or name in supported)
        ]


@dataclass(frozen=True)
class Settings:
    """The application's config, checked."""

    models: tuple[Model, ...]
    max_workers: int = DEFAULT_MAX_WORKERS
    precompute: bool = False

    def model(self, name: str) -> Model | None:
        """The model named *name*, or ``None``."""
        return next((model for model in self.models if model.name == name), None)

    def analyses(self) -> list[Analysis]:
        """The analyses the panel lists: the deck ones, and the served ones beside a simulated model."""
        served = any(model.served for model in self.models)
        return [
            analysis
            for analysis in ANALYSES.values()
            if analysis.source == DECK or (served and analysis.source == SERVED)
        ]


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} is not a mapping")
    return value


def _seconds(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{where} is not a positive number of seconds")
    return float(value)


#: The analyses an engine computes and an ``analyses`` block configures.
DECK_ANALYSES: dict[str, Analysis] = {
    name: analysis for name, analysis in ANALYSES.items() if analysis.source == DECK
}


def _engines(raw: Any) -> dict[str, Engine]:
    engines = dict(BUILTIN_ENGINES)
    for name, entry in _mapping(raw, "engines").items():
        where = f"engines.{name}"
        entry = _mapping(entry, where)
        builtin = BUILTIN_ENGINES.get(str(name))
        command = entry.get("command")
        if command is None and builtin is not None:
            command = list(builtin.command)
        if not isinstance(command, list) or not command:
            raise ValueError(f"{where}.command is not a list of arguments")
        analyses = entry.get("analyses")
        if analyses is not None:
            if unknown := sorted(set(analyses) - set(DECK_ANALYSES)):
                raise ValueError(f"{where}.analyses names no analysis {', '.join(unknown)}")
            analyses = frozenset(analyses)
        elif builtin is not None:
            analyses = builtin.analyses
        engines[str(name)] = Engine(
            str(name),
            tuple(str(part) for part in command),
            analyses,
            str(entry.get("version", builtin.version if builtin else "1")),
            dict(_mapping(entry.get("runtime"), f"{where}.runtime")),
        )
    return engines


def _setups(
    raw: Any, where: str, base: Mapping[str, Setup], default_deadline_s: float
) -> dict[str, Setup]:
    """*base* with the ``analyses`` block *raw* applied over it, key by key."""
    block = _mapping(raw, where)
    if unknown := sorted(set(block) - set(DECK_ANALYSES)):
        raise ValueError(f"{where} names no analysis {', '.join(unknown)}")
    setups: dict[str, Setup] = {}
    for name, analysis in DECK_ANALYSES.items():
        entry = _mapping(block.get(name), f"{where}.{name}")
        before = base.get(name) or Setup(True, dict(analysis.settings), default_deadline_s)
        overrides = _mapping(entry.get("settings"), f"{where}.{name}.settings")
        deadline = entry.get("deadline_s")
        setups[name] = Setup(
            enabled=bool(entry.get("enabled", before.enabled)),
            settings={**before.settings, **overrides},
            deadline_s=(
                before.deadline_s
                if deadline is None
                else _seconds(deadline, f"{where}.{name}.deadline_s")
            ),
        )
    return setups


def _model(
    entry: Any, index: int, root: Path, engines: Mapping[str, Engine], base: Mapping[str, Setup]
) -> Model:
    where = f"models[{index}]"
    entry = _mapping(entry, where)
    name, deck = entry.get("name"), entry.get("deck")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where}.name is missing")
    if not isinstance(deck, str) or not deck.strip():
        raise ValueError(f"{where}.deck is missing")
    engine_name = str(entry.get("engine", "pyat"))
    if engine_name not in engines:
        raise ValueError(
            f"{where}.engine names no engine {engine_name}; the engines: {', '.join(engines)}"
        )
    energies = entry.get("energies_gev") or []
    if not isinstance(energies, list) or any(
        isinstance(energy, bool) or not isinstance(energy, (int, float)) or energy <= 0
        for energy in energies
    ):
        raise ValueError(f"{where}.energies_gev is not a list of positive energies")
    return Model(
        name=name,
        label=str(entry.get("label") or name),
        deck=(root / deck).resolve(),
        engine=engines[engine_name],
        engine_settings=dict(_mapping(entry.get("engine_settings"), f"{where}.engine_settings")),
        energies_gev=tuple(float(energy) for energy in energies),
        setups=_setups(entry.get("analyses"), f"{where}.analyses", base, DEFAULT_DEADLINE_S),
    )


#: The served quantities each served analysis reads; a simulated model is offered the
#: analysis only when its wiring serves every one.
SERVED_NEEDS: dict[str, frozenset[str]] = {
    "beam_profile": frozenset({"s", "energy", "size_x", "size_y", "size_z"}),
    "bpm_readings": frozenset({"bpm_x", "bpm_y"}),
}


@dataclass(frozen=True)
class _Simulator:
    """What the render says of its simulator: its view's models and their facts."""

    models: tuple[Any, ...]
    physics_models: tuple[Any, ...]
    periodic: Mapping[str, Any]
    quantities: Mapping[str, list[Mapping[str, Any]]]

    def single_pass(self, model: Any) -> bool:
        return self.periodic.get(model.name) is False


def _simulator() -> _Simulator | None:
    """The render's simulator; ``None`` without a render or a readable view."""
    try:
        from osprey_connectors.simulation.view import SimulatorView
        from osprey_connectors.workspace import resolve_config_path

        render = Path(resolve_config_path()).parent
        view = SimulatorView.of_render(render)
        models, physics_models = view.models(), view.physics_models()
    except Exception:  # no render, no view, an unreadable one: no models to offer
        return None
    try:
        from osprey.apps.sdk import read_facts

        facts = read_facts(render)
    except Exception:  # unreadable facts: every model's path is unknown, a ring's
        facts = {}
    return _Simulator(
        models=tuple(models),
        physics_models=tuple(physics_models),
        periodic={
            str(entry.get("name")): entry.get("periodic") for entry in facts.get("models") or ()
        },
        quantities=dict(facts.get("served_quantities") or {}),
    )


def _served_model(model: Any, simulator: _Simulator, deadline_s: float) -> Model:
    quantities = tuple(simulator.quantities.get(model.name) or ())
    wired = {str(entry.get("quantity")) for entry in quantities}
    return Model(
        name=model.name,
        label=model.name,
        deck=Path(model.deck) if model.deck is not None else Path(),
        engine=Engine(str(model.engine), (), frozenset()),
        engine_settings={},
        energies_gev=(),
        setups={
            name: Setup(True, dict(ANALYSES[name].settings), deadline_s)
            for name, needs in SERVED_NEEDS.items()
            if needs <= wired
        },
        served=True,
        served_quantities=quantities,
    )


def _simulator_models(
    simulator: _Simulator | None, base: Mapping[str, Setup], deadline_s: float, *, decks: bool
) -> tuple[Model, ...]:
    """The served single-pass models, and with *decks* the pyAT ring decks, by name."""
    if simulator is None:
        return ()
    models: list[Model] = []
    for model in simulator.physics_models:
        if simulator.single_pass(model):
            models.append(_served_model(model, simulator, deadline_s))
        elif decks and model.engine == "pyat" and model.deck is not None:
            models.append(
                Model(
                    name=model.name,
                    label=model.name,
                    deck=Path(model.deck),
                    engine=BUILTIN_ENGINES["pyat"],
                    engine_settings={},
                    energies_gev=(),
                    setups=base,
                )
            )
    return tuple(models)


def _refuse_served_clashes(
    configured: tuple[Model, ...], served: tuple[Model, ...], simulator: _Simulator | None
) -> None:
    """Refuse a configured model that takes a served name or a single-pass deck."""
    names = {model.name for model in served}
    if clash := sorted(model.name for model in configured if model.name in names):
        raise ValueError(
            f"models names {', '.join(clash)}, a model the simulator serves; "
            "the panel lists it served, with no models entry"
        )
    if simulator is None:
        return
    single_pass = {
        Path(model.deck).resolve(): model.name
        for model in simulator.models
        if model.deck is not None and simulator.single_pass(model)
    }
    for index, model in enumerate(configured):
        if (owner := single_pass.get(model.deck.resolve())) is not None:
            raise ValueError(
                f"models[{index}].deck is the deck of {owner}, a single-pass model; "
                "the panel reads it from what the simulator serves, with no models entry"
            )


def load_settings(config: Mapping[str, Any], root: Path | None = None) -> Settings:
    """The application's config as settings.

    Args:
        config: The application's config, as the deployment rendered it.
        root: What a relative deck path is relative to; the working directory when
            omitted, which in the application's container is the deployment's root.

    Raises:
        ValueError: The config names something the application cannot run.
    """
    root = Path.cwd() if root is None else root
    deadline = config.get("deadline_s")
    default_deadline_s = (
        DEFAULT_DEADLINE_S if deadline is None else _seconds(deadline, "deadline_s")
    )
    base = _setups(config.get("analyses"), "analyses", {}, default_deadline_s)
    engines = _engines(config.get("engines"))
    listed = config.get("models")
    if listed is not None and not isinstance(listed, list):
        raise ValueError("models is not a list")
    simulator = _simulator()
    if listed is None:
        models = _simulator_models(simulator, base, default_deadline_s, decks=True)
    else:
        configured = tuple(
            _model(entry, index, root, engines, base) for index, entry in enumerate(listed)
        )
        names = [model.name for model in configured]
        if repeated := sorted({name for name in names if names.count(name) > 1}):
            raise ValueError(f"models names {', '.join(repeated)} more than once")
        served = _simulator_models(simulator, base, default_deadline_s, decks=False)
        _refuse_served_clashes(configured, served, simulator)
        models = configured + served
    workers = config.get("max_workers", DEFAULT_MAX_WORKERS)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("max_workers is not a positive whole number")
    return Settings(models=models, max_workers=workers, precompute=bool(config.get("precompute")))
