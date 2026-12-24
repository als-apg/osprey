"""The engine machine fixture declares its engine, and its plug-in serves the linac.

``tests/fixtures/engine_machine`` is a facility tree whose
``simulation/engines.yaml`` declares two source packages: the thin plug-in
``linac-engine``, registering the engine ``linac``, and the compiled kernel it
calls, ``linac-kernel`` (C through meson-python, GSL through pkg-config, the
version from VCS metadata). The container lane builds both in the engine
image; these cases hold what the host reads without building anything, and
serve the plug-in in process over a pure-Python stand-in for the kernel.
"""

from __future__ import annotations

import math
import shutil
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

import pytest

import osprey_connectors.simulation.composite as composite_module
from osprey import repo_layout
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.simulation.composite import Composite
from osprey_connectors.simulation.engines import (
    ENGINE_GROUP,
    EnginePlugin,
    PreparedFacts,
    prepared_facts,
)
from osprey_facility.engine_packages import read_declaration
from tests._builds import FRAMEWORK_CHECKS
from tests.facility._fixture_kind import read_entry_points_afresh

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "engine_machine"
PLUGIN = "engines/linac_engine"
KERNEL = "engines/linac_kernel"
ENGINE = "linac"
MODEL = "LINAC"
DECK = FIXTURE / "simulation" / "decks" / "linac.json"
HCM1, HCM2 = "LN:HCM1:KICK:SP", "LN:HCM2:KICK:SP"
BPMS = ("LN:BPM1:POSITION:X", "LN:BPM2:POSITION:X", "LN:BPM3:POSITION:X")
T0 = 1000.0

#: The kernel's ``transfer`` in Python: the product of each element's matrix.
KERNEL_STAND_IN = '''\
"""Stand-in for the compiled linac kernel: the same transfer, in Python."""

import math


def transfer(elements):
    total = (1.0, 0.0, 0.0, 1.0)
    for length, k1 in elements:
        if k1 > 0:
            w = math.sqrt(k1)
            m = (math.cos(w * length), math.sin(w * length) / w,
                 -w * math.sin(w * length), math.cos(w * length))
        elif k1 < 0:
            w = math.sqrt(-k1)
            m = (math.cosh(w * length), math.sinh(w * length) / w,
                 w * math.sinh(w * length), math.cosh(w * length))
        else:
            m = (1.0, length, 0.0, 1.0)
        a, b, c, d = total
        total = (m[0] * a + m[1] * c, m[0] * b + m[1] * d,
                 m[2] * a + m[3] * c, m[2] * b + m[3] * d)
    return total


def gsl_version():
    return "stand-in"
'''


def _pyproject(package: str) -> dict:
    return tomllib.loads((FIXTURE / package / "pyproject.toml").read_text(encoding="utf-8"))


# -- what the host reads -------------------------------------------------------------


def test_read_declaration_accepts_the_fixture() -> None:
    declaration = read_declaration(FIXTURE)

    assert declaration is not None
    assert [(p.form, p.spec) for p in declaration.packages] == [
        ("path", KERNEL),
        ("path", PLUGIN),
    ]
    kernel, plugin = declaration.packages
    assert kernel.system_build == ("gcc", "libc6-dev", "pkgconf", "libgsl-dev")
    assert kernel.system_run == ("libgsl28",)
    assert (plugin.system_build, plugin.system_run) == ((), ())
    assert [rel for rel, _ in declaration.inputs()] == [
        "simulation/engines.yaml",
        KERNEL,
        PLUGIN,
    ]


def test_the_plugins_static_engine_name_is_read() -> None:
    from osprey.deployment.wheel_build import refuse_dependency_engines_static

    assert _pyproject(PLUGIN)["project"]["entry-points"][ENGINE_GROUP] == {ENGINE: "linac_engine"}
    with pytest.raises(BuildProfileError) as refused:
        refuse_dependency_engines_static([f"./{PLUGIN}"], FIXTURE)
    assert f"(engine {ENGINE!r})" in str(refused.value)
    # The kernel registers no engine, so it is no second engine runtime.
    refuse_dependency_engines_static([f"./{KERNEL}"], FIXTURE)


def test_the_kernel_is_compiled_against_a_system_library_and_versioned_by_vcs() -> None:
    project = _pyproject(KERNEL)
    meson = (FIXTURE / KERNEL / "meson.build").read_text(encoding="utf-8")
    version_script = FIXTURE / KERNEL / "version.py"

    assert project["build-system"]["build-backend"] == "mesonpy"
    assert "setuptools-scm>=8" in project["build-system"]["requires"]
    assert project["project"]["dynamic"] == ["version"]
    assert "version" not in project["project"]
    assert "run_command('version.py', check: true)" in meson
    assert "dependency('gsl', method: 'pkg-config')" in meson
    assert version_script.stat().st_mode & 0o111, "meson runs version.py as a program"
    assert 'dist_name="linac-kernel"' in version_script.read_text(encoding="utf-8")


# -- the plug-in, served in process over the kernel stand-in -------------------------


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The plug-in installed with its entry points, the kernel stand-in beside it."""
    root = tmp_path_factory.mktemp("engine-machine-site")
    shutil.copytree(FIXTURE / PLUGIN / "src" / "linac_engine", root / "linac_engine")
    (root / "linac_kernel").mkdir()
    (root / "linac_kernel" / "__init__.py").write_text(KERNEL_STAND_IN, encoding="utf-8")
    info = root / "linac_engine-1.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: linac-engine\nVersion: 1.0.0\n", encoding="utf-8"
    )
    registered = _pyproject(PLUGIN)["project"]["entry-points"][ENGINE_GROUP]
    lines = [f"[{ENGINE_GROUP}]", *(f"{n} = {v}" for n, v in registered.items())]
    (info / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(root))
        read_entry_points_afresh()
        yield root
    for module in [m for m in sys.modules if m.startswith(("linac_engine", "linac_kernel"))]:
        del sys.modules[module]
    read_entry_points_afresh()


@pytest.fixture(scope="module")
def plugin(site: Path):  # noqa: ARG001
    import linac_engine

    return linac_engine


def test_the_plugin_states_the_engine_contract(plugin) -> None:
    assert isinstance(plugin, EnginePlugin)
    facts = prepared_facts(plugin.prepare(str(DECK), None, model=MODEL), engine=ENGINE, model=MODEL)
    assert facts == PreparedFacts(solve="single_pass", length_m=6.4)
    assert plugin.locate(str(DECK), "BPM2", model=MODEL) == (pytest.approx(4.9), 0.0)


def _expected_m12(kernel, run: list[tuple[float, float]]) -> float:
    return kernel.transfer(run)[1]


def test_the_response_matrix_is_the_kernels_m12(plugin, site: Path) -> None:  # noqa: ARG001
    import linac_kernel

    wiring = _wiring()
    answer = plugin.response_matrix(str(DECK), wiring, None, [HCM1, HCM2], {HCM1: 0.1, HCM2: 0.1})

    assert answer.rows == list(BPMS)
    assert answer.columns == [HCM1, HCM2]
    assert answer.row_positions == [4, 10, 12]
    assert answer.column_positions == [0, 6]
    qf, qd = (0.2, 1.5), (0.2, -1.5)
    expected = [
        [_expected_m12(linac_kernel, [(1.0, 0), qf, (1.0, 0)]), 0.0],
        [
            _expected_m12(linac_kernel, [(1.0, 0), qf, (1.0, 0), (0.5, 0), (1.0, 0), qd, (1.0, 0)]),
            _expected_m12(linac_kernel, [(1.0, 0), qd, (1.0, 0)]),
        ],
        [
            _expected_m12(
                linac_kernel,
                [(1.0, 0), qf, (1.0, 0), (0.5, 0), (1.0, 0), qd, (1.0, 0), (1.5, 0)],
            ),
            _expected_m12(linac_kernel, [(1.0, 0), qd, (1.0, 0), (1.5, 0)]),
        ],
    ]
    for got, want in zip(answer.matrix, expected, strict=True):
        assert got == pytest.approx(want)
    assert answer.matrix[0][0] > 0 and math.isfinite(answer.matrix[2][1])
    with pytest.raises(plugin.RequestRefused):
        plugin.response_matrix(str(DECK), wiring, None, [HCM1], {HCM1: 0.1}, kind="trajectory")


def _models() -> list[dict]:
    import yaml

    return yaml.safe_load((FIXTURE / "simulation" / "models.yaml").read_text(encoding="utf-8"))


def _wiring() -> list[dict]:
    """The model's wiring records, each with the ``direction`` a build writes on it."""
    return [
        {**record, "direction": "write" if record.get("inputs") else None}
        for record in _models()[0]["wiring"]
    ]


@pytest.fixture(scope="module")
def view_dir(site: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:  # noqa: ARG001
    from osprey.facility.views.outputs import render_facility_outputs
    from osprey_facility.build import build_facility
    from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG

    root = tmp_path_factory.mktemp("engine-machine")
    facility_dir = root / repo_layout.entry("facility").path
    shutil.copytree(FIXTURE, facility_dir)
    render_dir = root / "build"
    render_dir.mkdir(parents=True)
    document = build_facility(
        facility_dir, project_name="engine-machine", extra_checks=FRAMEWORK_CHECKS
    )
    render_facility_outputs(
        render_dir, document, IN_PROCESS_RENDER_CONFIG, facility_dir, omitted_reported=set()
    )
    return render_dir / "data" / "simulator"


def test_the_facility_builds_and_a_monitor_moves_after_a_corrector_write(
    plugin, view_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(composite_module, "default_config_path", lambda: None)
    served = Composite(view_dir, clock=lambda: T0, evolve=True, model_log=False)
    before = served.get(list(BPMS))
    assert all(float(before[name]) == 0.0 for name in BPMS)

    served.set({HCM1: 0.5})

    after = served.get([*BPMS, "LN:HCM1:KICK:RB"])
    assert float(after["LN:HCM1:KICK:RB"]) == 0.5
    # The model is linear: each monitor moves by the kick times its response to the corrector.
    response = plugin.response_matrix(str(DECK), _wiring(), None, [HCM1], {HCM1: 0.1})
    assert response.rows == list(BPMS)
    for name, (m12,) in zip(response.rows, response.matrix, strict=True):
        assert m12 != 0.0, name
        assert float(after[name]) == pytest.approx(0.5 * m12), name
