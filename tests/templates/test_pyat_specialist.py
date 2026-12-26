"""The pyat-specialist reads the simulator view and exists only beside a served deck.

``config_derived_context`` names the render's served decks as ``served_decks``:
one ``{model, path, periodic}`` for each model the agent facts list as served
whose engine states its deck a pyAT lattice (``deck_format: pyat``) and whose
facility-file record names a deck, ``path`` being the file the simulator view
writes for it and ``periodic`` the facts' word on whether its path closes. A
single-pass entry also carries ``twiss_in`` exactly as the engine's ``prepare``
normalises it. A model whose engine states no such deck, such as a ``pyorbit``
line, is never listed: the agent loads decks with pyAT. The agent's registry
entry is conditioned on that list, so a render serving none of
them renders no agent file and a CLAUDE.md that never names the agent. On a
render that serves one, the agent loads each such deck by that path and reads
channel wiring from the simulator view's variables file. Every path the agent
file names is relative to the deployment repo root, the directory
``mcp__python__execute`` runs its child in.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import NamedTuple

import pytest
from tests._builds import BuiltProject
from tests._facility_file import write_facility_v4, write_facility_views
from tests._helper_text import helper_text
from tests._preset_data import bundle_source_root

import osprey
from osprey.cli.templates.claude_code import config_derived_context
from osprey.facility.views.facts import FACTS_FILE, zero_source_facts
from osprey_facility import TEXTURE

AGENT = Path(".claude") / "agents" / "pyat-specialist.md"


#: The example facility's decks, the files its facility record names.
EXAMPLE_DECKS = (
    Path(osprey.__file__).parent / "templates" / "facilities" / "example" / "simulation" / "decks"
)

#: A single-pass ``twiss_in`` that states no ``closed_orbit``.
SHORT_TWISS = {
    "beta": [0.63, 9.6],
    "alpha": [-0.32, 2.42],
    "dispersion": [0.074, 0.018, 0.0, 0.0],
}


#: The ``deck_format`` each engine of these tests states; any other states none.
DECK_FORMATS = {"pyat": "pyat", "dt4acc": "pyat"}


def _model(name: str, engine: str, served: bool, periodic: bool | None = True) -> dict:
    return {
        "name": name,
        "engine": engine,
        "simulated": served,
        "solve": None,
        "periodic": periodic,
        "deck_format": DECK_FORMATS.get(engine),
    }


def _write_render(root: Path, models: list[dict], facility_models: list[dict]) -> None:
    facts = zero_source_facts({"code": "demo", "name": "demo", "description": None})
    facts["models"] = models
    (root / "data").mkdir()
    (root / "data" / FACTS_FILE).write_text(json.dumps(facts), encoding="utf-8")
    write_facility_v4(root, {"models": facility_models})


def _single_pass_settings(twiss: dict) -> dict:
    return {"pyat": {"solve": "single_pass", "twiss_in": twiss}}


def test_served_decks_are_the_served_physics_models_with_a_deck(tmp_path: Path) -> None:
    facts = zero_source_facts({"code": "demo", "name": "demo", "description": None})
    facts["models"] = [
        _model("SR", "pyat", True),
        _model("BTS", "pyat", True),
        _model("LTB", "pyat", False),
        _model("RING2", "pyat", True),
        _model(TEXTURE, TEXTURE, True),
    ]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / FACTS_FILE).write_text(json.dumps(facts), encoding="utf-8")
    facility = {
        "models": [
            {"name": "RING2", "engine": "pyat", "deck": "simulation/decks/ring2_lattice.mat"},
            {"name": "BTS", "engine": "pyat"},
            {"name": "LTB", "engine": "pyat", "deck": "simulation/decks/LTB.json"},
            {"name": "SR", "engine": "pyat", "deck": "simulation/decks/SR.json"},
        ]
    }
    write_facility_v4(tmp_path, facility)

    assert config_derived_context({}, tmp_path)["served_decks"] == [
        {"model": "RING2", "path": "build/data/simulator/decks/RING2.mat", "periodic": True},
        {"model": "SR", "path": "build/data/simulator/decks/SR.json", "periodic": True},
    ]


def test_a_single_pass_entry_carries_twiss_in_as_prepare_normalises_it(tmp_path: Path) -> None:
    from osprey.simulation.engines.pyat import TWISS_LENGTHS, prepare

    settings = _single_pass_settings(SHORT_TWISS)
    _write_render(
        tmp_path,
        [_model("BTS", "pyat", True, periodic=False)],
        [
            {
                "name": "BTS",
                "engine": "pyat",
                "deck": "simulation/decks/BTS.json",
                "settings": settings,
            }
        ],
    )

    (entry,) = config_derived_context({}, tmp_path)["served_decks"]

    assert entry["model"] == "BTS"
    assert entry["path"] == "build/data/simulator/decks/BTS.json"
    assert entry["periodic"] is False
    prepared = prepare(EXAMPLE_DECKS / "BTS.json", settings, model="BTS").twiss_in
    assert prepared is not None
    assert set(entry["twiss_in"]) == set(TWISS_LENGTHS) == set(prepared)
    for key, values in prepared.items():
        assert entry["twiss_in"][key] == values.tolist(), key
        assert len(entry["twiss_in"][key]) == TWISS_LENGTHS[key][0], key
    assert entry["twiss_in"]["closed_orbit"] == [0.0] * 6
    json.dumps(entry)


def test_a_periodic_entry_carries_no_twiss_in(tmp_path: Path) -> None:
    _write_render(
        tmp_path,
        [_model("SR", "pyat", True)],
        [{"name": "SR", "engine": "pyat", "deck": "simulation/decks/SR.json"}],
    )

    (entry,) = config_derived_context({}, tmp_path)["served_decks"]

    assert "twiss_in" not in entry


def test_a_pyorbit_only_render_serves_no_deck(tmp_path: Path) -> None:
    _write_render(
        tmp_path,
        [_model("LINAC", "pyorbit", True, periodic=False)],
        [{"name": "LINAC", "engine": "pyorbit", "deck": "simulation/decks/linac.xdxf"}],
    )

    assert config_derived_context({}, tmp_path)["served_decks"] == []


def test_a_ring_on_another_engine_with_a_pyat_deck_is_a_deck_the_agent_loads(
    tmp_path: Path,
) -> None:
    _write_render(
        tmp_path,
        [_model("SR", "dt4acc", True)],
        [{"name": "SR", "engine": "dt4acc", "deck": "simulation/decks/SR.json"}],
    )
    context = config_derived_context({}, tmp_path)
    context["enabled_agents"] = {"pyat-specialist"}

    assert context["served_decks"] == [
        {"model": "SR", "path": "build/data/simulator/decks/SR.json", "periodic": True}
    ]
    text = _render_agent(context)
    assert 'at.load_lattice("build/data/simulator/decks/SR.json")' in text
    assert "pyAT cannot load" not in text


def test_a_model_whose_engine_states_no_deck_format_is_not_loaded(tmp_path: Path) -> None:
    model = _model("SR", "pyat", True)
    model["deck_format"] = None
    _write_render(
        tmp_path,
        [model],
        [{"name": "SR", "engine": "pyat", "deck": "simulation/decks/SR.json"}],
    )

    assert config_derived_context({}, tmp_path)["served_decks"] == []


def _render_agent(context: dict) -> str:
    from osprey.cli.templates.manager import TemplateManager

    return helper_text(TemplateManager().jinja_env, "pyat-specialist", context)


def test_a_pyorbit_line_beside_a_ring_lists_only_the_ring_deck(tmp_path: Path) -> None:
    from osprey.cli.templates.manager import TemplateManager

    _write_render(
        tmp_path,
        [
            _model("LINAC", "pyorbit", True, periodic=False),
            _model("SR", "pyat", True),
        ],
        [
            {"name": "LINAC", "engine": "pyorbit", "deck": "simulation/decks/linac.xdxf"},
            {"name": "SR", "engine": "pyat", "deck": "simulation/decks/SR.json"},
        ],
    )
    context = config_derived_context({}, tmp_path)
    context["enabled_agents"] = {"pyat-specialist"}

    assert context["served_decks"] == [
        {"model": "SR", "path": "build/data/simulator/decks/SR.json", "periodic": True}
    ]
    text = helper_text(TemplateManager().jinja_env, "pyat-specialist", context)
    assert 'at.load_lattice("build/data/simulator/decks/SR.json")' in text
    assert ".xdxf" not in text
    assert 'at.load_lattice("build/data/simulator/decks/LINAC' not in text
    models = text.split("## The Models You Load")[1].split("## Import Surface")[0]
    assert "`LINAC` is served too, by an engine pyAT cannot load" in models
    assert "`data/facility_facts.md`" in models
    assert "outside what this deployment simulates" in models
    assert "- `LINAC`" not in models


#: Ring-only instructions a single-pass line must never be given.
RING_ONLY_INSTRUCTIONS = (
    "find_orbit4",
    "find_m44",
    "get_chrom",
    "latticedata.tune",
    "Report tunes as computed",
    "Dynamic-aperture (DA) tracking",
    "local-momentum-aperture (LMA)",
    "## The 4D Recipe",
    "## Inline Stability Guards",
    "## Optics and Orbit Recipes",
)


def test_a_line_only_render_gives_no_ring_recipe_and_propagates_from_twiss_in(
    tmp_path: Path,
) -> None:
    _write_render(
        tmp_path,
        [_model("BTS", "pyat", True, periodic=False)],
        [
            {
                "name": "BTS",
                "engine": "pyat",
                "deck": "simulation/decks/BTS.json",
                "settings": _single_pass_settings(SHORT_TWISS),
            }
        ],
    )
    context = config_derived_context({}, tmp_path)
    context["enabled_agents"] = {"pyat-specialist"}

    text = _render_agent(context)

    for instruction in RING_ONLY_INSTRUCTIONS:
        assert instruction not in text, instruction
    for line in text.splitlines():
        if "lattice4d" in line:
            pytest.fail(f"a line-only render names lattice4d: {line!r}")
    assert "- `BTS`: `build/data/simulator/decks/BTS.json` (single-pass)" in text
    assert "## Single-Pass Recipe" in text
    assert 'lattice = at.load_lattice("build/data/simulator/decks/BTS.json")' in text
    assert "twiss_in=twiss_in" in text
    assert "at.lattice_track(" in text
    for key in ("beta", "alpha", "dispersion"):
        assert str(SHORT_TWISS[key]) in text, key
    assert str([0.0] * 6) in text
    assert "no closed orbit, no tunes, no chromaticity" in text


def test_a_ring_render_carries_no_single_pass_recipe(tmp_path: Path) -> None:
    _write_render(
        tmp_path,
        [_model("SR", "pyat", True)],
        [{"name": "SR", "engine": "pyat", "deck": "simulation/decks/SR.json"}],
    )
    context = config_derived_context({}, tmp_path)
    context["enabled_agents"] = {"pyat-specialist"}

    text = _render_agent(context)

    assert "Single-Pass" not in text
    assert "(periodic)" not in text
    assert "served too" not in text


def test_a_render_with_no_facts_serves_no_deck(tmp_path: Path) -> None:
    assert config_derived_context({}, tmp_path)["served_decks"] == []


def test_the_agent_loads_a_mat_deck_by_the_file_the_view_writes(tmp_path: Path) -> None:
    from osprey.cli.templates.manager import TemplateManager

    facts = zero_source_facts({"code": "demo", "name": "demo", "description": None})
    facts["models"] = [_model("SR", "pyat", True)]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / FACTS_FILE).write_text(json.dumps(facts), encoding="utf-8")
    facility = {
        "models": [{"name": "SR", "engine": "pyat", "deck": "simulation/decks/sr_lattice.mat"}]
    }
    write_facility_v4(tmp_path, facility)
    context = config_derived_context({}, tmp_path)
    context["enabled_agents"] = {"pyat-specialist"}

    text = helper_text(TemplateManager().jinja_env, "pyat-specialist", context)

    assert "- `SR`: `build/data/simulator/decks/SR.mat`" in text
    assert 'at.load_lattice("build/data/simulator/decks/SR.mat")' in text
    assert ".json" not in text.split("## The Models You Load")[1].split("## Import Surface")[0]


def test_the_demo_agent_loads_the_served_deck_and_reads_the_variables_file(
    built_demo: BuiltProject,
) -> None:
    text = (built_demo.build_dir / AGENT).read_text(encoding="utf-8")

    assert "`SR`" in text
    assert "build/data/simulator/decks/SR.json" in text
    assert "at.load_lattice(" in text
    assert "build/data/simulator/variables.json" in text
    assert "va_bindings.json" not in text
    assert "osprey.simulation" not in text


def test_the_demo_agent_scopes_every_ring_recipe_to_the_periodic_decks_by_name(
    built_demo: BuiltProject,
) -> None:
    text = (built_demo.build_dir / AGENT).read_text(encoding="utf-8")
    models = text.split("## The Models You Load")[1].split("## Import Surface")[0]

    assert "- `BR`: `build/data/simulator/decks/BR.json` (periodic)" in models
    assert "- `SR`: `build/data/simulator/decks/SR.json` (periodic)" in models
    assert "- `BTS`: `build/data/simulator/decks/BTS.json` (single-pass)" in models
    assert "- `LTB`: `build/data/simulator/decks/LTB.json` (single-pass)" in models
    scope = models.split("The ring recipes below")[1]
    assert "apply to the periodic\ndecks `BR`, `SR` only.\n" in scope
    assert "The single-pass decks `BTS`, `LTB` follow the Single-Pass Recipe." in scope
    assert 'lattice = at.load_lattice("build/data/simulator/decks/BR.json")' in text
    single_pass = text.split("## Single-Pass Recipe")[1].split("\n## ")[0]
    for instruction in ("find_orbit4", "find_m44", "get_chrom", "lattice4d"):
        assert instruction not in single_pass, instruction
    assert "twiss_in=twiss_in" in single_pass


#: A file path the agent file names in backticks or a quoted string literal.
_SIMULATOR_PATH = re.compile(r"[`\"]([^`\"\s]*data/simulator/[^`\"\s]+)[`\"]")


def test_every_simulator_path_the_agent_names_resolves_in_the_executor_frame(
    built_demo: BuiltProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each deck and the variables file exist where ``execute`` resolves them.

    The executor runs the child with the deployment repo root as its working
    directory, so a relative path in the prompt is only right when it names a
    file under that root.
    """
    from osprey.mcp_server.python_executor.executor import _resolve_project_root
    from osprey_connectors.simulation.view import VARIABLES_FILE

    text = (built_demo.build_dir / AGENT).read_text(encoding="utf-8")
    paths = sorted(set(_SIMULATOR_PATH.findall(text)))
    assert any(path.endswith(f"/{VARIABLES_FILE}") for path in paths), paths
    assert any("/decks/" in path for path in paths), paths

    monkeypatch.chdir(built_demo.repo)
    root = _resolve_project_root()
    assert root.resolve() == built_demo.repo.resolve()
    missing = [path for path in paths if not (root / path).exists()]
    assert missing == [], f"the agent file names {missing}, which do not exist under {root}"


class _TextureOnlyRender(NamedTuple):
    project: Path
    warnings: list[str]


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@pytest.fixture(scope="module")
def texture_only(tmp_path_factory: pytest.TempPathFactory) -> _TextureOnlyRender:
    """The demo bundle rendered with ``simulation.models: [texture]``.

    The facility file still holds the deck-bearing ``SR``; the render serves
    only ``texture``, and ``claude_code.agents.pyat-specialist.enabled`` is
    switched on by hand. The warnings the render logs are collected.
    """
    from osprey.cli.build_profile import resolve_build_profile
    from osprey.cli.templates.manager import TemplateManager
    from osprey.utils.config_writer import config_update_fields

    manager = TemplateManager()
    bundle = "demo"
    project = manager.create_project(
        project_name="texture-only",
        output_dir=tmp_path_factory.mktemp("texture-only"),
        data_bundle=bundle,
        context={"channel_finder_mode": "hierarchical"},
        repo_root=bundle_source_root(bundle),
    )
    profile, _profile_dir = resolve_build_profile(None, preset="demo")
    config_update_fields(project / "config.yml", profile.config)
    config_update_fields(
        project / "config.yml",
        {
            "simulation.models": [TEXTURE],
            "claude_code.agents.pyat-specialist.enabled": True,
        },
    )
    manager.generate_manifest(
        project,
        "texture-only",
        "demo",
        {},
        artifacts=manager._effective_artifacts(bundle, None),
    )
    write_facility_views(project, bundle)
    collect = _Collect()
    registry_logger = logging.getLogger("osprey.registry.mcp")
    registry_logger.addHandler(collect)
    try:
        manager.regenerate_claude_code(project)
    finally:
        registry_logger.removeHandler(collect)
    return _TextureOnlyRender(project, collect.lines)


@pytest.fixture(scope="module")
def texture_only_render(texture_only: _TextureOnlyRender) -> Path:
    return texture_only.project


def test_a_texture_only_render_lists_the_deck_model_as_not_served(
    texture_only_render: Path,
) -> None:
    facts = json.loads((texture_only_render / "data" / FACTS_FILE).read_text(encoding="utf-8"))
    served = {model["name"]: model["simulated"] for model in facts["models"]}
    assert served == {"BR": False, "BTS": False, "LTB": False, "SR": False, TEXTURE: True}


def test_a_texture_only_render_has_no_pyat_specialist(texture_only_render: Path) -> None:
    assert not (texture_only_render / AGENT).exists()
    claude_md = (texture_only_render / "CLAUDE.md").read_text(encoding="utf-8")
    assert "pyat-specialist" not in claude_md


def test_a_hand_enabled_agent_with_no_served_deck_is_left_out_with_one_line(
    texture_only: _TextureOnlyRender,
) -> None:
    assert not (texture_only.project / AGENT).exists()
    lines = [line for line in texture_only.warnings if "pyat-specialist" in line]
    assert lines == ["Agent 'pyat-specialist' is left out: it needs a simulated model with a deck"]
