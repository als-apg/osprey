"""The deployment's choices: decks, engines, the analyses each model runs, and their bounds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from lattice_app.catalog import ANALYSES
from lattice_app.config import DECK_ANALYSES, DEFAULT_DEADLINE_S, Settings, load_settings

from tests._builds import FRAMEWORK_CHECKS, BuiltProject

PYORBIT_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "pyorbit_machine"


def _config(**over: Any) -> dict[str, Any]:
    return {"models": [{"name": "sr", "deck": "decks/sr.lte"}], **over}


def test_a_model_defaults_to_pyat_and_every_analysis(tmp_path: Path) -> None:
    settings = load_settings(_config(), tmp_path)

    [model] = settings.models
    assert model.engine.name == "pyat"
    assert model.deck == tmp_path / "decks" / "sr.lte"
    assert model.label == "sr"
    assert model.offered() == list(DECK_ANALYSES)
    assert model.setups["da"].settings == dict(ANALYSES["da"].settings)
    assert model.setups["da"].deadline_s == DEFAULT_DEADLINE_S
    assert settings.max_workers == 2
    assert settings.precompute is False


def test_the_facility_chooses_which_analyses_run_their_settings_and_their_bound(
    tmp_path: Path,
) -> None:
    config = _config(
        deadline_s=600,
        analyses={
            "da": {"settings": {"nturns": 128, "n_angles": 9, "n_bisect": 8}, "deadline_s": 1200},
            "footprint": {"enabled": False},
        },
    )

    [model] = load_settings(config, tmp_path).models

    assert "footprint" not in model.offered()
    da = model.setups["da"]
    assert (da.settings["nturns"], da.settings["n_angles"], da.settings["n_bisect"]) == (128, 9, 8)
    # A setting the facility does not name keeps its default.
    assert da.settings["amp_max_mm"] == ANALYSES["da"].settings["amp_max_mm"]
    assert da.deadline_s == 1200
    assert model.setups["optics"].deadline_s == 600


def test_a_model_overrides_the_shared_block(tmp_path: Path) -> None:
    config = {
        "analyses": {"lma": {"settings": {"nturns": 256}}},
        "models": [
            {"name": "sr", "deck": "sr.lte"},
            {
                "name": "booster",
                "deck": "/abs/booster.lte",
                "energies_gev": [0.425, 6],
                "analyses": {"lma": {"enabled": False}, "da": {"settings": {"nturns": 64}}},
            },
        ],
    }

    sr, booster = load_settings(config, tmp_path).models

    assert sr.setups["lma"].settings["nturns"] == 256
    assert "lma" not in booster.offered()
    assert booster.setups["da"].settings["nturns"] == 64
    assert booster.deck == Path("/abs/booster.lte")
    assert booster.energies_gev == (0.425, 6.0)


def test_an_engine_offers_only_what_it_computes(tmp_path: Path) -> None:
    config = {
        "engines": {
            "aps": {"command": ["python", "-m", "aps.engine"], "analyses": ["optics", "lma"]}
        },
        "models": [
            {"name": "a", "deck": "a.lte", "engine": "aps"},
            {"name": "b", "deck": "b.lte", "engine": "elegant"},
        ],
    }

    a, b = load_settings(config, tmp_path).models

    assert a.engine.command == ("python", "-m", "aps.engine")
    assert a.offered() == ["optics", "lma"]
    assert b.offered() == ["optics", "chromaticity", "da", "lma"]


def test_an_engine_runtime_block_needs_no_command_for_a_builtin(tmp_path: Path) -> None:
    config = {
        "engines": {
            "elegant": {"runtime": {"mpi_ranks": 16}},
            "aps": {"command": ["python", "/aps/engine.py"], "runtime": {"nice": 10}},
        },
        "models": [
            {"name": "a", "deck": "a.lte", "engine": "elegant"},
            {"name": "b", "deck": "b.lte", "engine": "aps"},
        ],
    }

    a, b = load_settings(config, tmp_path).models

    assert a.engine.command[1:] == ("-m", "lattice_app.engines.elegant")
    assert a.engine.analyses == frozenset({"optics", "chromaticity", "da", "lma"})
    assert a.engine.runtime == {"mpi_ranks": 16}
    assert b.engine.runtime == {"nice": 10}


def test_no_models_block_offers_no_model_in_a_bare_directory(tmp_path: Path) -> None:
    assert load_settings({}, tmp_path).models == ()


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"models": {}}, "models is not a list"),
        ({"models": [{"deck": "a.lte"}]}, "models[0].name is missing"),
        ({"models": [{"name": "a"}]}, "models[0].deck is missing"),
        (
            {"models": [{"name": "a", "deck": "a.lte", "engine": "mad"}]},
            "models[0].engine names no engine mad",
        ),
        (
            {"models": [{"name": "a", "deck": "a"}, {"name": "a", "deck": "b"}]},
            "models names a more than once",
        ),
        (
            {"models": [{"name": "a", "deck": "a", "energies_gev": [0]}]},
            "models[0].energies_gev is not a list of positive energies",
        ),
        (_config(analyses={"orbit": {}}), "analyses names no analysis orbit"),
        (_config(deadline_s=0), "deadline_s is not a positive number of seconds"),
        (_config(max_workers=0), "max_workers is not a positive whole number"),
        (_config(engines={"x": {"command": "run"}}), "engines.x.command is not a list"),
    ],
)
def test_a_config_the_application_cannot_run_is_named(
    tmp_path: Path, config: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message.replace("[", r"\[").replace("]", r"\]")):
        load_settings(config, tmp_path)


# -- what the simulator serves -------------------------------------------------------


def _from_render(
    render: Path, monkeypatch: pytest.MonkeyPatch, config: dict[str, Any] | None = None
) -> Settings:
    monkeypatch.setenv("OSPREY_CONFIG", str(render / "config.yml"))
    return load_settings(config or {}, render)


def _view_deck(render: Path, name: str) -> Path:
    from osprey_connectors.simulation.view import SimulatorView

    deck = SimulatorView.of_render(render).model(name).deck
    assert deck is not None
    return Path(deck)


def test_an_example_pyat_line_is_served_its_bpm_readings_and_no_ring_analysis(
    built_demo: BuiltProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _from_render(built_demo.build_dir, monkeypatch)

    for line in ("BTS", "LTB"):
        model = settings.model(line)
        assert model is not None, f"the app offers no model {line}"
        assert model.served
        assert model.offered() == ["bpm_readings"]
        assert model.engine.name == "pyat"
        assert model.engine.command == ()
        assert model.energies_gev == ()
        quantities = {entry["quantity"] for entry in model.served_quantities}
        assert quantities == {"bpm_x", "bpm_y"}
    for ring in ("BR", "SR"):
        model = settings.model(ring)
        assert model is not None and not model.served
        assert model.offered() == list(DECK_ANALYSES)
        assert model.served_quantities == ()


def test_served_models_are_listed_beside_a_configured_models_block(
    built_demo: BuiltProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _from_render(
        built_demo.build_dir, monkeypatch, {"models": [{"name": "booster", "deck": "b.lte"}]}
    )

    assert [model.name for model in settings.models] == ["booster", "BTS", "LTB"]
    assert [model.served for model in settings.models] == [False, True, True]


def test_a_configured_model_named_as_a_served_one_is_refused_by_name(
    built_demo: BuiltProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="models names BTS, a model the simulator serves"):
        _from_render(
            built_demo.build_dir, monkeypatch, {"models": [{"name": "BTS", "deck": "b.lte"}]}
        )


def test_a_configured_deck_of_a_single_pass_model_is_refused_by_name(
    built_demo: BuiltProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = built_demo.build_dir
    deck = _view_deck(render, "LTB").resolve()
    # The entry spells the deck another way: relative, through a detour.
    detour = Path("..") / render.name / deck.relative_to(render.resolve())

    with pytest.raises(ValueError, match=r"models\[0\]\.deck is the deck of LTB, a single-pass"):
        _from_render(render, monkeypatch, {"models": [{"name": "transfer", "deck": str(detour)}]})


def test_a_configured_ring_deck_keeps_todays_path(
    built_demo: BuiltProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    render = built_demo.build_dir
    deck = _view_deck(render, "SR")

    settings = _from_render(render, monkeypatch, {"models": [{"name": "ring", "deck": str(deck)}]})

    ring = settings.model("ring")
    assert ring is not None and not ring.served
    assert ring.offered() == list(DECK_ANALYSES)


@pytest.fixture(scope="module")
def pyorbit_render(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The pyorbit fixture machine, built and rendered."""
    import shutil

    from osprey import repo_layout
    from osprey.facility.views.outputs import render_facility_outputs
    from osprey_facility.build import build_facility
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

    root = tmp_path_factory.mktemp("pyorbit-served-models")
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(PYORBIT_FIXTURE, facility_dir)
    document = build_facility(
        facility_dir, project_name="pyorbit-machine", extra_checks=FRAMEWORK_CHECKS
    )
    render = root / "render"
    render.mkdir()
    render_facility_outputs(
        render, document, IN_PROCESS_RENDER_CONFIG, facility_dir, omitted_reported=set()
    )
    return render


@pytest.mark.slow
def test_the_pyorbit_line_is_served_both_single_pass_analyses(
    pyorbit_render: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    [line] = _from_render(pyorbit_render, monkeypatch).models

    assert (line.name, line.engine.name, line.served) == ("LINE", "pyorbit", True)
    assert line.offered() == ["beam_profile", "bpm_readings"]
    assert line.energies_gev == ()
    assert {entry["quantity"] for entry in line.served_quantities} >= {
        "s",
        "energy",
        "size_x",
        "size_y",
        "size_z",
        "bpm_x",
        "bpm_y",
    }
