"""The engine host states what this Python registers and answers engine calls.

``--inventory`` writes one JSON object :func:`parse_inventory` reads, listing
every distribution that registers each engine name. ``--serve`` answers call
frames on stdin with result frames on the original stdout, while whatever an
engine prints goes to stderr. Errors cross with every membership that holds,
every public attribute, the engine's ``error_text`` and the traceback.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import types
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from osprey_connectors.simulation import _engine_host as engine_host
from osprey_connectors.simulation._engine_wire import decode
from osprey_connectors.simulation.engine_runtime import parse_inventory
from osprey_connectors.simulation.engines import ENGINE_GROUP, ENGINE_HOST_PROTOCOL

HOST = [sys.executable, "-m", "osprey_connectors.simulation._engine_host"]
ENGINE = "ehfix"

#: The fixture engine: every outcome the error frame distinguishes.
ENGINE_SOURCE = '''
from types import SimpleNamespace

from osprey_connectors.simulation.engines import FacilityDefectError

print("ehfix engine imported")

deckless_start_values = True


class Refused(ValueError):
    """A refusal that is also a ValueError."""


class Diverged(RuntimeError):
    """A solve failure."""


REFUSAL_ERRORS = (Refused,)
SOLVE_ERRORS = (Diverged,)


class ElementStop(FacilityDefectError):
    def __init__(self, element, count):
        super().__init__(f"element {element} stated {count} times")
        self.element = element
        self.count = count
        self.where = object()
        self._private = 1


def locate(deck, element, *, model=None):
    print("noise from locate")
    return (deck, element, model)


def prepare(deck, settings, *, model=None):
    if settings == "broken":
        return SimpleNamespace(solve="periodic")
    return SimpleNamespace(solve="periodic", length_m=196, extra="dropped")


def start_values(deck, wiring, settings, *, readbacks=None, value_types=None, shapes=None):
    raise ElementStop(("QF", 3), 2)


def describe(wiring_record):
    raise Refused(f"{wiring_record} is not served")


def build(model, wiring, deck, settings, active=None):
    raise Diverged("no closed orbit")


def error_variables(*args):
    raise ValueError("plain value error")


def scenario_stops(*args):
    from osprey_facility.errors import FacilityBuildError

    raise FacilityBuildError(
        "engine-invalid", "QF", ["deck.lat"], "rename it", record_kind="device", detail="unknown"
    )


def served_settings(settings, carry):
    return {"first": carry(settings["x"]), "second": carry((1, 2))}


def error_text(exc):
    return f"ehfix says: {exc}"
'''


def _dist_info(site: Path, dist: str, version: str, module: str) -> None:
    info = site / f"{dist.replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    (info / "entry_points.txt").write_text(f"[{ENGINE_GROUP}]\n{ENGINE} = {module}\n")


#: The fixture's two installs, in the order they stand on the path.
_INSTALLS = ("first", "second")


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two installed distributions, both registering ``ehfix``.

    Each has a path entry of its own. Entry points come in path order and,
    within one directory, in the order the filesystem lists it — which no
    test can fix. Two entries make ``ehfix-a`` first on every machine.
    """
    root = tmp_path_factory.mktemp("engine_host_site")
    first, second = (root / name for name in _INSTALLS)
    first.mkdir()
    second.mkdir()
    (first / "ehfix_engine.py").write_text(ENGINE_SOURCE)
    (second / "ehfix_engine_b.py").write_text(ENGINE_SOURCE)
    _dist_info(first, "ehfix-a", "1.0", "ehfix_engine")
    _dist_info(second, "ehfix-b", "2.0", "ehfix_engine_b")
    return root


def _env(site: Path) -> dict[str, str]:
    env = dict(os.environ)
    installs = [str(site / name) for name in _INSTALLS]
    env["PYTHONPATH"] = os.pathsep.join([*installs, *filter(None, [env.get("PYTHONPATH")])])
    return env


# -- Inventory, in process ---------------------------------------------------


def _entry(name: str, value: str, dist: str) -> metadata.EntryPoint:
    entry = metadata.EntryPoint(name=name, value=value, group=ENGINE_GROUP)
    return entry._for(SimpleNamespace(name=dist))  # type: ignore[attr-defined,no-any-return]


@pytest.fixture
def registered(monkeypatch: pytest.MonkeyPatch) -> None:
    """``dup`` registered by dist-a and dist-b, ``bare`` by dist-a alone."""
    full = types.ModuleType("engine_host_stub_full")
    for name in ("locate", "prepare", "start_values", "describe", "build", "advance"):
        setattr(full, name, lambda *a, **k: None)
    full.deckless_start_values = True  # type: ignore[attr-defined]
    full.deck_format = "pyat"  # type: ignore[attr-defined]
    full.REFUSAL_ERRORS = (ValueError,)  # type: ignore[attr-defined]
    bare = types.ModuleType("engine_host_stub_bare")
    bare.locate = lambda *a, **k: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, full.__name__, full)
    monkeypatch.setitem(sys.modules, bare.__name__, bare)
    found = metadata.EntryPoints(
        [
            _entry("dup", full.__name__, "dist-a"),
            _entry("bare", bare.__name__, "dist-a"),
            _entry("dup", bare.__name__, "dist-b"),
        ]
    )

    def entry_points(**selection: Any) -> metadata.EntryPoints:
        return found.select(**selection) if selection else found

    versions = {
        "dist-a": "1.2",
        "dist-b": "3.4",
        "osprey-framework": "9.9",
        "osprey-connectors": "8.8",
    }

    def version(dist: str) -> str:
        if dist not in versions:
            raise metadata.PackageNotFoundError(dist)
        return versions[dist]

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    monkeypatch.setattr(metadata, "version", version)


@pytest.mark.usefixtures("registered")
def test_inventory_lists_a_duplicate_registration_under_both_distributions(tmp_path: Path) -> None:
    found = engine_host.inventory(record=tmp_path / "absent.json")

    assert found["registrants"] == {"bare": ["dist-a"], "dup": ["dist-a", "dist-b"]}
    engines = found["engines"]
    assert isinstance(engines, dict)
    assert engines["dup"] == {
        "distribution": "dist-a",
        "version": "1.2",
        "module": "engine_host_stub_full",
        "names": [
            "locate",
            "prepare",
            "start_values",
            "describe",
            "build",
            "advance",
            "deck_format",
            "deckless_start_values",
            "REFUSAL_ERRORS",
        ],
        "values": {"deckless_start_values": True, "deck_format": "pyat"},
    }
    assert engines["bare"]["names"] == ["locate"]
    assert engines["bare"]["values"] == {"deckless_start_values": False}
    assert (found["protocol"], found["osprey"], found["connectors"]) == (
        ENGINE_HOST_PROTOCOL,
        "9.9",
        "8.8",
    )
    assert (found["declared_distributions"], found["declaration_digest"]) == ([], None)

    parsed = parse_inventory(json.loads(json.dumps(found)))
    assert parsed.registrants["dup"] == ("dist-a", "dist-b")
    assert parsed.engines["dup"].distribution == "dist-a"
    assert parsed.names["bare"] == ("locate",)


@pytest.mark.usefixtures("registered")
def test_inventory_carries_the_declaration_the_install_layer_recorded(tmp_path: Path) -> None:
    record = tmp_path / "engine-packages.json"
    record.write_text(json.dumps({"distributions": ["dist-b"], "digest": "abc123"}))

    found = engine_host.inventory(record=record)

    assert found["declared_distributions"] == ["dist-b"]
    assert found["declaration_digest"] == "abc123"
    parsed = parse_inventory(found)
    assert parsed.declared_distributions == ("dist-b",)
    assert parsed.declaration_digest == "abc123"


@pytest.mark.usefixtures("registered")
def test_inventory_reads_the_default_record_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = tmp_path / "engine-packages.json"
    record.write_text(json.dumps({"distributions": [], "digest": "d"}))
    monkeypatch.setattr(engine_host, "DECLARATION_RECORD", record)

    assert engine_host.inventory()["declaration_digest"] == "d"


@pytest.mark.usefixtures("registered")
def test_a_malformed_declaration_record_is_refused(tmp_path: Path) -> None:
    record = tmp_path / "engine-packages.json"
    record.write_text(json.dumps({"distributions": "dist-b", "digest": "d"}))

    with pytest.raises(ValueError, match="distributions"):
        engine_host.inventory(record=record)


def test_an_engine_that_cannot_import_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    found = metadata.EntryPoints([_entry("ghost", "engine_host_no_such_module", "dist-g")])
    monkeypatch.setattr(
        metadata, "entry_points", lambda **sel: found.select(**sel) if sel else found
    )

    with pytest.raises(ImportError, match="'ghost' registered by dist-g"):
        engine_host.inventory(record=Path("/nonexistent/engine-packages.json"))


# -- Inventory, as a process -------------------------------------------------

#: Runs ``--inventory`` with this Python's engines narrowed to the fixture's.
_INVENTORY_SCRIPT = textwrap.dedent(
    """
    import sys
    from importlib import metadata

    real = metadata.entry_points

    def entry_points(**selection):
        found = real(**selection)
        if selection.get("group") != "{group}":
            return found
        return metadata.EntryPoints(
            e for e in found if e.dist is not None and e.dist.name.startswith("ehfix")
        )

    metadata.entry_points = entry_points
    from osprey_connectors.simulation._engine_host import main

    sys.exit(main(["--inventory"]))
    """
).format(group=ENGINE_GROUP)


def test_inventory_process_writes_one_object_and_keeps_engine_prints_off_it(site: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _INVENTORY_SCRIPT],
        env=_env(site),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert "ehfix engine imported" in done.stderr
    found = json.loads(done.stdout)
    assert found["registrants"] == {ENGINE: ["ehfix-a", "ehfix-b"]}
    assert found["engines"][ENGINE]["distribution"] == "ehfix-a"
    assert found["engines"][ENGINE]["version"] == "1.0"
    assert found["engines"][ENGINE]["module"] == "ehfix_engine"
    assert found["engines"][ENGINE]["values"] == {"deckless_start_values": True}
    parse_inventory(found)


def test_the_host_needs_a_mode() -> None:
    done = subprocess.run(HOST, capture_output=True, text=True, timeout=120, check=False)

    assert done.returncode != 0
    assert "--inventory" in done.stderr


# -- Serving -----------------------------------------------------------------


class _Host:
    """One ``--serve`` process, spoken to frame by frame."""

    def __init__(self, site: Path) -> None:
        self.process = subprocess.Popen(
            [*HOST, "--serve"],
            env=_env(site),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        # A host that stops answering fails the test instead of hanging it.
        self._guard = threading.Timer(120, self.process.kill)
        self._guard.start()

    def send(self, frame: dict[str, Any]) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(frame) + "\n")
        self.process.stdin.flush()

    def receive(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        line = self.process.stdout.readline()
        assert line, "the host closed its frame channel"
        frame = json.loads(line)
        assert isinstance(frame, dict)
        return frame

    def call(self, call_id: int, fn: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.send({"id": call_id, "engine": ENGINE, "fn": fn, "args": list(args), "kwargs": kwargs})
        return self.receive()

    def close(self) -> str:
        # communicate() closes stdin itself; closing it first makes Python 3.11's
        # communicate() flush a closed pipe.
        _, stderr = self.process.communicate(timeout=60)
        self._guard.cancel()
        return stderr


@pytest.fixture
def host(site: Path) -> Any:
    running = _Host(site)
    yield running
    if running.process.poll() is None:
        running.process.kill()
        running.process.communicate()
    running._guard.cancel()


def test_a_call_returns_its_encoded_value_and_engine_prints_go_to_stderr(host: _Host) -> None:
    reply = host.call(1, "locate", {"$path": "/decks/ring.lat"}, "QF", model="ring")

    assert reply["id"] == 1
    assert decode(reply["ok"]) == (Path("/decks/ring.lat"), "QF", "ring")
    stderr = host.close()
    assert host.process.returncode == 0
    assert "noise from locate" in stderr


def test_prepare_answers_with_prepared_facts(host: _Host) -> None:
    reply = host.call(2, "prepare", "deck.lat", None, model="ring")

    assert reply["ok"] == {
        "$record": {
            "type": "osprey_connectors.simulation.engines.PreparedFacts",
            "fields": {"solve": "periodic", "length_m": 196.0},
        }
    }


def test_a_prepare_without_length_travels_as_a_contract_violation(host: _Host) -> None:
    error = host.call(3, "prepare", "deck.lat", "broken", model="ring")["error"]

    assert error["class"] == "osprey_connectors.simulation.engines.PrepareContractError"
    assert set(error["is"]) == {"prepare_contract", "value"}
    assert error["attrs"] == {
        "engine": ENGINE,
        "model": "ring",
        "field": "length_m",
        "reason": "no `length_m`",
    }


def test_a_refusal_that_is_a_value_error_carries_both_memberships(host: _Host) -> None:
    error = host.call(4, "describe", "BPM1")["error"]

    assert error["class"] == "ehfix_engine.Refused"
    assert set(error["is"]) == {"refusal", "value"}
    assert error["text"] == "BPM1 is not served"
    assert error["error_text"] == "ehfix says: BPM1 is not served"
    assert "Traceback" in error["traceback"]
    assert "in describe" in error["traceback"]


def test_an_element_stop_carries_every_public_attribute_through_the_wire(host: _Host) -> None:
    error = host.call(5, "start_values", "deck", {}, None)["error"]

    assert error["is"] == ["facility_defect"]
    # ``where`` is an object the wire cannot carry; ``_private`` is not public.
    assert error["attrs"] == {"element": {"$tuple": ["QF", 3]}, "count": 2}
    assert decode(error["attrs"]["element"]) == ("QF", 3)


def test_a_solve_failure_and_a_plain_value_error(host: _Host) -> None:
    solve = host.call(6, "build", "m", {}, "deck", {})["error"]
    plain = host.call(7, "error_variables", "deck")["error"]

    assert solve["is"] == ["solve"]
    assert plain["is"] == ["value"]
    assert plain["class"] == "ValueError"


def test_a_facility_build_error_is_both_build_and_defect(host: _Host) -> None:
    pytest.importorskip("osprey_facility.errors")
    error = host.call(8, "scenario_stops")["error"]

    assert set(error["is"]) == {"facility_build", "facility_defect"}
    assert error["attrs"]["kind"] == "engine-invalid"
    assert error["attrs"]["sources"] == {"$tuple": ["deck.lat"]}
    assert error["attrs"]["record_kind"] == "device"


def test_a_callable_travels_as_a_callback_the_caller_answers(host: _Host) -> None:
    host.send(
        {
            "id": 9,
            "engine": ENGINE,
            "fn": "served_settings",
            "args": [{"x": 5}, {"$callback": 0}],
            "kwargs": {},
        }
    )

    first = host.receive()
    assert first == {"id": 9, "callback": 0, "args": [5]}
    host.send({"id": 9, "result": 50})
    second = host.receive()
    assert second == {"id": 9, "callback": 0, "args": [{"$tuple": [1, 2]}]}
    host.send({"id": 9, "result": {"$tuple": ["a", "b"]}})

    assert decode(host.receive()["ok"]) == {"first": 50, "second": ("a", "b")}


def test_bad_requests_get_an_error_and_the_host_keeps_serving(host: _Host) -> None:
    host.send({"id": 10, "engine": "nope", "fn": "locate", "args": [], "kwargs": {}})
    unknown_engine = host.receive()
    unknown_fn = host.call(11, "__class__")
    assert host.process.stdin is not None
    host.process.stdin.write("not json\n")
    host.process.stdin.flush()
    garbled = host.receive()
    after = host.call(12, "locate", "d", "e")

    assert unknown_engine["id"] == 10
    assert "nope" in unknown_engine["error"]["text"]
    assert unknown_fn["id"] == 11
    assert "__class__" in unknown_fn["error"]["text"]
    assert garbled["id"] is None and "error" in garbled
    assert decode(after["ok"]) == ("d", "e", None)
