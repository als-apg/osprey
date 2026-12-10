"""The response ``kind`` carried from the callers to the engine.

The request resolver checks the kind before anything is read, the child payload
carries it, the child's solve passes it to an engine whose ``response_matrix``
takes it, calls one that takes none as before for the orbit kind and refuses
any other kind for it, and the ``model_response_matrix`` tool takes it as a
parameter whose default keeps every existing call unchanged. The render is the
SDK tests' two-cell ring.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from osprey.mcp_server.python_executor import executor
from osprey.mcp_server.python_executor.tools import (
    model_response_matrix as tool,
)
from osprey.simulation import model_request
from osprey.simulation.response import (
    DEFAULT_KIND,
    RESPONSE_KINDS,
    RESULT_TAG,
    solve_and_print,
)
from tests._facility_file import write_facility_document, write_facility_v4
from tests.apps.test_sdk_model import RING, _ring_render
from tests.mcp_server.conftest import assert_raises_error

CORRECTOR = "COR_1:X:SP"

#: How a reader's refusal of a facility file it cannot read ends.
REBUILD = "-- rebuild with osprey build"


@pytest.fixture
def ring(tmp_path: Path) -> Path:
    return _ring_render(tmp_path / "render")


def _answer(rows: list[str], columns: list[str]) -> Any:
    return types.SimpleNamespace(
        rows=rows, columns=columns, matrix=[[1.0] * len(columns) for _ in rows], unsolved={}
    )


def _fake_engine(
    monkeypatch: pytest.MonkeyPatch, name: str, *, takes_kind: bool
) -> list[dict[str, Any]]:
    """Install an engine module whose ``response_matrix`` records each call."""
    calls: list[dict[str, Any]] = []
    module = types.ModuleType(name)

    if takes_kind:

        def response_matrix(_deck, _wiring, _settings, correctors, step, *, kind="orbit"):
            calls.append({"correctors": correctors, "step": step, "kind": kind})
            return _answer(["BPM_1:X"], correctors)

    else:

        def response_matrix(_deck, _wiring, _settings, correctors, step):  # type: ignore[misc]
            calls.append({"correctors": correctors, "step": step})
            return _answer(["BPM_1:X"], correctors)

    module.response_matrix = response_matrix  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, name, module)
    return calls


def _printed(payload: dict[str, Any]) -> dict[str, Any]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        solve_and_print(payload)
    tag, body = out.getvalue().strip().split(" ", 1)
    assert tag == RESULT_TAG
    line: dict[str, Any] = json.loads(body)
    return line


def _payload(ring: Path, engine_name: str, **extra: Any) -> dict[str, Any]:
    return {
        "render_root": str(ring),
        "model": RING,
        "engine_module": engine_name,
        "correctors": [CORRECTOR],
        "steps": {CORRECTOR: 0.1},
        **extra,
    }


# ---------------------------------------------------------------------------
# The request and its payload
# ---------------------------------------------------------------------------


class TestRequest:
    def test_the_kinds_are_orbit_then_trajectory_and_orbit_is_the_default(self):
        assert RESPONSE_KINDS == ("orbit", "trajectory")
        assert DEFAULT_KIND == "orbit"

    def test_a_request_without_a_kind_is_the_orbit_kind_and_its_payload_says_so(self, ring):
        request = model_request.resolve_model_request(RING, None, render_root=ring)

        assert request.kind == "orbit"
        assert model_request.child_payload(request)["kind"] == "orbit"

    def test_the_trajectory_kind_is_carried_into_the_payload_and_the_script(self, ring):
        request = model_request.resolve_model_request(
            RING, None, render_root=ring, kind="trajectory"
        )

        assert request.kind == "trajectory"
        assert model_request.child_payload(request)["kind"] == "trajectory"
        assert '"kind": "trajectory"' in model_request.child_script(request)

    def test_the_kind_changes_nothing_else_in_the_request(self, ring):
        orbit = model_request.resolve_model_request(RING, None, render_root=ring)
        trajectory = model_request.resolve_model_request(
            RING, None, render_root=ring, kind="trajectory"
        )

        orbit_payload = model_request.child_payload(orbit)
        trajectory_payload = model_request.child_payload(trajectory)
        orbit_payload.pop("kind")
        trajectory_payload.pop("kind")
        assert orbit_payload == trajectory_payload

    @pytest.mark.parametrize("kind", ["tune", "", "ORBIT", None, 1, ["orbit"]])
    def test_an_unknown_kind_is_refused_naming_the_two(self, tmp_path, kind):
        # A render that does not exist: the kind is refused before anything is read.
        with pytest.raises(model_request.ModelRequestRefused) as refused:
            model_request.resolve_model_request(
                RING, None, render_root=tmp_path / "nowhere", kind=kind
            )

        assert "'orbit'" in refused.value.message
        assert "'trajectory'" in refused.value.message
        assert "kind" in refused.value.message
        assert "'orbit'" in refused.value.suggestion


# ---------------------------------------------------------------------------
# The child's solve
# ---------------------------------------------------------------------------


class TestChildSolve:
    @pytest.mark.parametrize("kind", RESPONSE_KINDS)
    def test_an_engine_that_takes_a_kind_is_passed_it(self, ring, monkeypatch, kind):
        calls = _fake_engine(monkeypatch, "kind_engine", takes_kind=True)

        line = _printed(_payload(ring, "kind_engine", kind=kind))

        assert calls == [{"correctors": [CORRECTOR], "step": {CORRECTOR: 0.1}, "kind": kind}]
        assert line["columns"] == [CORRECTOR]

    def test_a_payload_without_a_kind_asks_for_the_orbit_kind(self, ring, monkeypatch):
        calls = _fake_engine(monkeypatch, "kind_engine", takes_kind=True)

        _printed(_payload(ring, "kind_engine"))

        assert [call["kind"] for call in calls] == ["orbit"]

    def test_an_engine_without_a_kind_is_called_as_before_for_the_orbit_kind(
        self, ring, monkeypatch
    ):
        calls = _fake_engine(monkeypatch, "plain_engine", takes_kind=False)

        line = _printed(_payload(ring, "plain_engine", kind="orbit"))

        assert calls == [{"correctors": [CORRECTOR], "step": {CORRECTOR: 0.1}}]
        assert line["columns"] == [CORRECTOR]
        assert line["matrix"] == [[1.0]]

    def test_an_engine_without_a_kind_refuses_any_other_kind_naming_the_engine(
        self, ring, monkeypatch
    ):
        calls = _fake_engine(monkeypatch, "plain_engine", takes_kind=False)

        line = _printed(_payload(ring, "plain_engine", kind="trajectory"))

        assert calls == []
        assert line["cause"] == "request"
        assert "plain_engine" in line["refused"]
        assert "trajectory" in line["refused"]
        assert "orbit" in line["refused"]

    def test_an_engine_taking_keyword_arguments_is_passed_the_kind(self, ring, monkeypatch):
        seen: dict[str, Any] = {}
        module = types.ModuleType("keywords_engine")

        def response_matrix(_deck, _wiring, _settings, correctors, _step, **options):
            seen.update(options)
            return _answer(["BPM_1:X"], correctors)

        module.response_matrix = response_matrix  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, module.__name__, module)

        _printed(_payload(ring, "keywords_engine", kind="trajectory"))

        assert seen == {"kind": "trajectory"}


class TestThePyatEngine:
    def test_the_orbit_kind_named_or_not_solves_the_same_matrix(self, ring):
        request = model_request.resolve_model_request(RING, None, render_root=ring)
        named = model_request.resolve_model_request(RING, None, render_root=ring, kind="orbit")

        plain = _printed(model_request.child_payload(request))
        explicit = _printed(model_request.child_payload(named))

        assert plain["columns"]
        assert plain == explicit

    def test_the_trajectory_kind_reaches_the_engine_which_refuses_a_ring_without_turns(self, ring):
        request = model_request.resolve_model_request(
            RING, None, render_root=ring, kind="trajectory"
        )

        line = _printed(model_request.child_payload(request))

        assert line["cause"] == "request"
        assert "trajectory" in line["refused"]


# ---------------------------------------------------------------------------
# The tool
# ---------------------------------------------------------------------------


def _solved(seen: dict[str, Any]) -> Any:
    line = {"rows": ["BPM_1:X"], "columns": [CORRECTOR], "matrix": [[2.0]], "missing": {}}

    async def execute_code(**arguments: Any) -> executor.ExecutionResult:
        seen["code"] = arguments["code"]
        return executor.ExecutionResult(
            success=True, stdout=f"{RESULT_TAG} {json.dumps(line)}\n", stderr=""
        )

    return execute_code


class TestTool:
    def test_the_kind_defaults_to_orbit(self):
        import inspect

        parameter = inspect.signature(tool.model_response_matrix).parameters["kind"]
        assert parameter.default == "orbit"

    def test_a_call_without_a_kind_runs_the_orbit_request(self, ring, monkeypatch):
        seen: dict[str, Any] = {}
        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: ring)
        monkeypatch.setattr(executor, "execute_code", _solved(seen))

        result = json.loads(asyncio.run(tool.model_response_matrix(model=RING)))

        request = model_request.resolve_model_request(RING, None, render_root=ring)
        assert seen["code"] == model_request.child_script(request)
        assert '"kind": "orbit"' in seen["code"]
        assert result["matrix"] == [[2.0]]

    def test_the_trajectory_kind_reaches_the_child(self, ring, monkeypatch):
        seen: dict[str, Any] = {}
        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: ring)
        monkeypatch.setattr(executor, "execute_code", _solved(seen))

        asyncio.run(tool.model_response_matrix(model=RING, kind="trajectory"))

        request = model_request.resolve_model_request(
            RING, None, render_root=ring, kind="trajectory"
        )
        assert seen["code"] == model_request.child_script(request)

    def test_an_unknown_kind_is_a_validation_error_before_the_child_starts(self, ring, monkeypatch):
        async def execute_code(**_: Any) -> executor.ExecutionResult:
            raise AssertionError("no child may start")

        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: ring)
        monkeypatch.setattr(executor, "execute_code", execute_code)

        with assert_raises_error() as raised:
            asyncio.run(tool.model_response_matrix(model=RING, kind="tune"))

        envelope = raised["envelope"]
        assert envelope["error_type"] == "validation_error"
        assert "'tune'" in envelope["error_message"]
        assert "'trajectory'" in envelope["error_message"]

    def test_an_engine_refusal_of_the_kind_is_a_validation_error(self, ring, monkeypatch):
        refused = {"refused": "answers only the orbit response", "cause": "request"}

        async def execute_code(**_: Any) -> executor.ExecutionResult:
            return executor.ExecutionResult(
                success=True, stdout=f"{RESULT_TAG} {json.dumps(refused)}\n", stderr=""
            )

        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: ring)
        monkeypatch.setattr(executor, "execute_code", execute_code)

        with assert_raises_error() as raised:
            asyncio.run(tool.model_response_matrix(model=RING, kind="trajectory"))

        envelope = raised["envelope"]
        assert envelope["error_type"] == "validation_error"
        assert "answers only the orbit response" in envelope["error_message"]


# ---------------------------------------------------------------------------
# The facility file the step is read from
# ---------------------------------------------------------------------------


def _ring_document(ring: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((ring / "facility.json").read_text(encoding="utf-8"))
    document.pop("schema", None)
    return document


class TestFacilityFile:
    @pytest.mark.foreign_header
    def test_a_v3_facility_file_is_refused_naming_the_rebuild(self, ring):
        path = write_facility_document(
            ring, _ring_document(ring), schema="osprey.facility.facility/3"
        )

        with pytest.raises(model_request.ModelRequestRefused) as raised:
            model_request.resolve_model_request(RING, None, render_root=ring)

        assert raised.value.message == (
            f"{path} is osprey.facility.facility/3; this reader reads "
            f"osprey.facility.facility/4 {REBUILD}"
        )
        assert raised.value.message.count(str(path)) == 1
        assert "osprey build" in raised.value.suggestion

    @pytest.mark.foreign_header
    def test_a_header_less_facility_file_is_refused(self, ring):
        write_facility_document(ring, _ring_document(ring), schema=None)

        with pytest.raises(model_request.ModelRequestRefused) as raised:
            model_request.resolve_model_request(RING, None, render_root=ring)

        assert "a document without a schema header" in raised.value.message
        assert raised.value.message.endswith(REBUILD)

    def test_a_v4_facility_file_reads_the_step_as_before(self, ring):
        before = model_request.resolve_model_request(RING, None, render_root=ring)
        write_facility_v4(ring, _ring_document(ring))

        after = model_request.resolve_model_request(RING, None, render_root=ring)

        assert after.corrector_delta == before.corrector_delta
        assert after.steps == before.steps

    @pytest.mark.foreign_header
    def test_the_tool_answers_a_v3_facility_file_with_a_validation_error(self, ring, monkeypatch):
        write_facility_document(ring, _ring_document(ring), schema="osprey.facility.facility/3")

        async def execute_code(**_: Any) -> executor.ExecutionResult:
            raise AssertionError("no child may start")

        monkeypatch.setattr("osprey.utils.config_paths.resolve_config_dir", lambda: ring)
        monkeypatch.setattr(executor, "execute_code", execute_code)

        with assert_raises_error(error_type="validation_error") as raised:
            asyncio.run(tool.model_response_matrix(model=RING))

        assert raised["envelope"]["error_message"].endswith(REBUILD)


@pytest.mark.parametrize("error_type", ["defect", "build"])
def test_cause_classifies_any_facility_defect_as_facility(error_type: str) -> None:
    """A contract FacilityDefectError, raised by any engine, is a facility cause."""
    from osprey.simulation.response import _cause
    from osprey_connectors.simulation.engines import FacilityDefectError
    from osprey_facility.errors import FacilityBuildError

    exc = (
        FacilityDefectError("x")
        if error_type == "defect"
        else FacilityBuildError("source-invalid", "x", [], "fix x", record_kind="path", detail="x")
    )
    assert _cause(exc, types.SimpleNamespace()) == "facility"


# ---------------------------------------------------------------------------
# A kind the engine does not serve: the engine decides, the answer is a refusal
# ---------------------------------------------------------------------------

#: The kinds a pyorbit model does not serve: one the request resolver knows,
#: and one it does not (the child is handed it as a payload states it).
UNSERVED_KINDS = ("trajectory", "tune")


class TestAKindTheLocalEngineDoesNotServe:
    """The pyorbit engine, in the child, refuses before its simulator is imported."""

    @pytest.mark.parametrize("kind", UNSERVED_KINDS)
    def test_a_kind_the_pyorbit_engine_does_not_serve_is_a_request_refusal(self, ring, kind):
        pytest.importorskip("osprey_pyorbit.engine")

        line = _printed(_payload(ring, "osprey_pyorbit.engine", kind=kind))

        assert line["cause"] == "request"
        assert repr(kind) in line["refused"]
        assert "orbit" in line["refused"]

    def test_an_unknown_kind_for_an_engine_taking_none_is_a_request_refusal(
        self, ring, monkeypatch
    ):
        calls = _fake_engine(monkeypatch, "plain_engine", takes_kind=False)

        line = _printed(_payload(ring, "plain_engine", kind="tune"))

        assert calls == []
        assert line["cause"] == "request"
        assert "tune" in line["refused"]


# ---------------------------------------------------------------------------
# A routed engine: its functions take any arguments here, the engine decides there
# ---------------------------------------------------------------------------


class _InProcessHost:
    """A route's host session served in this process.

    Each call runs the plug-in's function here; an error it raises crosses
    the same error body the engine host writes, so the caller sees exactly
    the class the proxy rebuilds.
    """

    def __init__(self, plugin: types.ModuleType) -> None:
        self.plugin = plugin

    def call(self, engine: str, fn: str, args: Any, kwargs: Any) -> Any:
        from osprey_connectors.simulation._engine_host import error_body
        from osprey_connectors.simulation.engine_proxy import _rebuild_error

        try:
            return getattr(self.plugin, fn)(*args, **kwargs)
        except Exception as exc:
            raise _rebuild_error(
                error_body(exc, self.plugin, fn=fn), engine=engine, fn=fn
            ) from None


class _Refused(ValueError):
    """The routed stub engine's refusal."""


def _routed_engine(
    monkeypatch: pytest.MonkeyPatch, name: str, *, takes_kind: bool
) -> list[dict[str, Any]]:
    """Install, as module *name*, a routed engine whose host runs a stub plug-in."""
    from osprey_connectors.simulation.engine_proxy import RemoteEngine

    calls = _fake_engine(monkeypatch, f"{name}_plugin", takes_kind=takes_kind)
    plugin = sys.modules[f"{name}_plugin"]
    if takes_kind:
        inner = plugin.response_matrix

        def response_matrix(deck, wiring, settings, correctors, step, *, kind="orbit"):
            if kind != "orbit":
                raise _Refused(f"response kind {kind!r} is not one this engine answers")
            return inner(deck, wiring, settings, correctors, step, kind=kind)

        plugin.response_matrix = response_matrix  # type: ignore[attr-defined]
    plugin.REFUSAL_ERRORS = (_Refused,)  # type: ignore[attr-defined]
    route = types.SimpleNamespace(
        image="stub@sha256:1",
        inventory=types.SimpleNamespace(
            engines={name: types.SimpleNamespace(module=name)},
            names={name: ("response_matrix", "REFUSAL_ERRORS")},
            values={},
        ),
    )
    engine = RemoteEngine(route, name, _InProcessHost(plugin))  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, name, engine)
    return calls


class TestARoutedEngine:
    def test_a_routed_engine_takes_any_kind_keyword_as_far_as_the_caller_can_see(self, monkeypatch):
        from osprey.simulation.response import _FORWARDED, _kind_taking

        _routed_engine(monkeypatch, "routed_plain", takes_kind=False)

        assert _kind_taking(sys.modules["routed_plain"].response_matrix) == _FORWARDED

    @pytest.mark.parametrize("kind", UNSERVED_KINDS)
    def test_a_routed_engine_taking_no_kind_refuses_another_kind_as_a_request(
        self, ring, monkeypatch, kind
    ):
        calls = _routed_engine(monkeypatch, "routed_plain", takes_kind=False)

        line = _printed(_payload(ring, "routed_plain", kind=kind))

        assert calls == []
        assert line["cause"] == "request"
        assert "routed_plain" in line["refused"]
        assert kind in line["refused"]
        assert "TypeError" not in line["refused"]

    def test_a_routed_engine_taking_no_kind_answers_the_orbit_kind(self, ring, monkeypatch):
        calls = _routed_engine(monkeypatch, "routed_plain", takes_kind=False)

        line = _printed(_payload(ring, "routed_plain", kind="orbit"))

        assert calls == [{"correctors": [CORRECTOR], "step": {CORRECTOR: 0.1}}]
        assert line["columns"] == [CORRECTOR]

    @pytest.mark.parametrize("kind", UNSERVED_KINDS)
    def test_a_routed_engine_taking_a_kind_decides_and_its_refusal_is_a_request(
        self, ring, monkeypatch, kind
    ):
        calls = _routed_engine(monkeypatch, "routed_kind", takes_kind=True)

        line = _printed(_payload(ring, "routed_kind", kind=kind))

        assert calls == []
        assert line["cause"] == "request"
        assert repr(kind) in line["refused"]

    def test_a_routed_engine_taking_a_kind_is_passed_the_orbit_kind(self, ring, monkeypatch):
        calls = _routed_engine(monkeypatch, "routed_kind", takes_kind=True)

        line = _printed(_payload(ring, "routed_kind", kind="orbit"))

        assert calls == [{"correctors": [CORRECTOR], "step": {CORRECTOR: 0.1}, "kind": "orbit"}]
        assert line["columns"] == [CORRECTOR]

    def test_a_type_error_inside_a_routed_engine_stays_loud(self, ring, monkeypatch):
        _routed_engine(monkeypatch, "routed_broken", takes_kind=True)
        plugin = sys.modules["routed_broken_plugin"]

        def response_matrix(*_args, kind="orbit"):  # noqa: ARG001 -- a kind-taking signature
            raise TypeError("unsupported operand type(s) for +: 'int' and 'str'")

        plugin.response_matrix = response_matrix  # type: ignore[attr-defined]

        with pytest.raises(Exception, match="unsupported operand"):
            _printed(_payload(ring, "routed_broken", kind="orbit"))
