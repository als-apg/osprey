"""The put surface a served virtual accelerator offers a client, from the far side of the wire.

A client reaches the virtual accelerator through two transports and one model
RPC, and each refuses what the served view does not mark writable:

* a Channel Access put and a PVAccess put to a BPM readback, to a locked
  setpoint (the limits record that says ``writable: false``) and to a physics
  model's status address are each refused, and the value reads back as it was.
  A PVAccess put is completed with an error; Channel Access put completion
  carries no status, so there the refusal is the value that does not move;
* a fault is a variable of the model, never a served name: a Channel Access
  search for one finds no PV, though the model RPC reads the same name;
* the runner claims no control channel of its own: a search for ``reset``, the
  name its control PV would take under the served (empty) prefix, finds no PV
  on either transport;
* a put above a setpoint's limits band is refused on either transport, as the
  in-process simulator refuses it, and the setpoint reads back as it was;
* a model RPC ``set`` on a server booted without ``VA_MODEL_WRITE_TOKEN`` is
  refused whatever token the client presents, and the model variable it named
  reads back as it was.

None of it is decidable without a served container, so this module boots one
``osprey-va-full`` container of its own over the demo view, publishing a
Channel Access port and a pvAccess port and setting no model write token. The
session container of ``conftest.py`` is not used: it publishes no pvAccess
port, and the band legs write a corrector this module owns outright.

Every Channel Access operation happens in a subprocess that leaves through
``os._exit``, for the reasons ``conftest.py`` gives; this process never becomes
a Channel Access client. PVAccess operations run in this process through a p4p
client context built per call, after the environment naming the container's
port is in place.

The whole directory is opt-in behind ``OSPREY_VA_E2E_ENABLE=1``; the skip is
applied by ``conftest.pytest_collection_modifyitems``.
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from osprey_connectors_tests._harness._ports import reserved_ports
from tests.va._collection import assert_module_collected
from tests.va.e2e import conftest as e2e_conftest

#: Container-name prefix; ``_serving`` appends the run's own reserved port.
CONTAINER_PREFIX = "osprey-va-e2e-put-surface"

#: The instance the container serves as.
INSTANCE = "virtual_accelerator"

#: A local run on Apple Silicon is emulated.
BOOT_TIMEOUT_S = 180.0

#: What the readiness probe waits for.
PROBE_CHANNEL = e2e_conftest.READINESS_ADDRESS

#: Bound on a search this module expects to answer, and on one it expects to
#: go unanswered: a name the server holds is found well inside it.
SEARCH_TIMEOUT_S = 10.0

#: The prefix of the one line a Channel Access child reports on; the client
#: library writes notices of its own to the same stream.
REPORT_MARK = "REPORT "

#: Bound on one Channel Access subprocess.
CA_CHILD_TIMEOUT_S = 60.0

#: Bound on one PVAccess operation.
PVA_TIMEOUT_S = 30.0

# -- the served names --------------------------------------------------------

#: A BPM readback of the lane model: its first horizontal monitor.
BPM_READBACK = e2e_conftest.LANE.monitor_x

#: A setpoint the demo's limits records lock with ``writable: false``.
LOCKED_SETPOINT = e2e_conftest.LANE.locked_setpoint

#: The status address of the lane model.
MODEL_STATUS = e2e_conftest.LANE.status_address

#: The three names no put moves, with the value each put carries: far from
#: anything the name reads, so a put that landed could not pass for one that
#: did not.
REFUSED_PUTS: dict[str, Any] = {
    BPM_READBACK: 0.25,
    LOCKED_SETPOINT: 4321.0,
    MODEL_STATUS: "failed",
}

#: That monitor's offset fault, as the model RPC names it.
FAULT_NAME = f"{e2e_conftest.LANE_MODEL}/{BPM_READBACK}/offset"

#: The name the runner's reset control PV would be served as. The served
#: prefix is empty, so it is the base name alone.
RESET_CONTROL_NAME = "reset"

#: The corrector a limits record bands at both ends, the band's top, and a put
#: above the band by an eighth of its width: refused, never clamped.
BANDED_SETPOINT = e2e_conftest.BOUNDED_SETPOINT
BAND_HIGH = e2e_conftest.LANE.band[1]
OUT_OF_BAND_VALUE = BAND_HIGH + (BAND_HIGH - e2e_conftest.LANE.band[0]) / 8

#: The value the refused model RPC ``set`` carries, in metres, and the token
#: the client presents with it.
FAULT_VALUE_M = 1e-3
PRESENTED_TOKEN = "any-token"


#: Floor for this module's own test count -- a guard against a refactor that
#: leaves the file importable but empty, which would otherwise pass silently.
MIN_COLLECTED_TESTS = 10


# ---------------------------------------------------------------------------
# The container
# ---------------------------------------------------------------------------


def _ca_child(port: int, body: str) -> dict[str, Any]:
    """Run *body* as a Channel Access client of the container on *port*; its JSON report.

    *body* is the body of a coroutine that binds ``out``, a JSON-serialisable
    dict, which the child writes and flushes before leaving through
    ``os._exit``. aioca is asyncio-only, so the child runs that coroutine once.
    """
    indented = "".join(f"    {line}\n" for line in body.splitlines())
    code = (
        "import asyncio, json, os, sys, aioca\n"
        "out = {}\n"
        "async def main():\n"
        f"{indented}"
        "asyncio.run(main())\n"
        f"sys.stdout.write('\\n' + {REPORT_MARK!r} + json.dumps(out) + '\\n')\n"
        "sys.stdout.flush()\n"
        "os._exit(0)\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=CA_CHILD_TIMEOUT_S,
        env=e2e_conftest.ca_client_environment(port),
    )
    lines = [line for line in run.stdout.splitlines() if line.startswith(REPORT_MARK)]
    assert lines, f"the Channel Access child reported nothing:\n{run.stdout}\n{run.stderr}"
    report: dict[str, Any] = json.loads(lines[-1][len(REPORT_MARK) :])
    return report


def _served(port: int) -> bool:
    """Whether the container on *port* answers the probe channel, asked out of process."""
    try:
        report = _ca_child(
            port,
            f"v = await aioca.caget({PROBE_CHANNEL!r}, timeout=2.0, throw=False)\n"
            "out['value'] = True if v.ok else None",
        )
    except (subprocess.TimeoutExpired, AssertionError):
        return False
    return report.get("value") is not None


@dataclass(frozen=True)
class Served:
    """The container's two published ports."""

    ca: int
    pva: int


@contextlib.contextmanager
def _serving() -> Iterator[Served]:
    """Boot one container with no model write token; yield its two ports.

    The published ports and the server's own ports are the same numbers, since
    a search reply carries the server's own port; the Channel Access port also
    names the container.
    """
    with reserved_ports(2) as (port, pva_port):
        with e2e_conftest.serving_container(
            f"{CONTAINER_PREFIX}-{port}",
            port,
            "-e",
            f"EPICS_PVAS_SERVER_PORT={pva_port}",
            "-e",
            f"VA_INSTANCE={INSTANCE}",
            "-p",
            f"127.0.0.1:{pva_port}:{pva_port}/tcp",
            *e2e_conftest.demo_data_run_args(),
            boot_timeout=BOOT_TIMEOUT_S,
            served=_served,
        ):
            yield Served(ca=port, pva=pva_port)


@pytest.fixture(scope="module")
def served() -> Iterator[Served]:
    """The container, up and serving, for the life of this module."""
    e2e_conftest.require_image()
    with _serving() as ports:
        yield ports


# ---------------------------------------------------------------------------
# The two transports
# ---------------------------------------------------------------------------


def _ca_put(port: int, address: str, value: Any) -> dict[str, Any]:
    """One Channel Access put to *address*, with the value read before and after.

    The report holds ``connected``, ``before``, ``put`` (whether the server
    completed the put) and, when it did not, ``error`` (what it answered), and
    ``after``, read off the wire once the put completed. A text *value* reads
    the channel as text.
    """
    datatype = "aioca.DBR_STRING" if isinstance(value, str) else "None"
    read = f"await aioca.caget({address!r}, datatype={datatype}, timeout=5.0, throw=False)"
    return _ca_child(
        port,
        "def plain(v):\n"
        "    if not v.ok: return None\n"
        "    return v.tolist() if hasattr(v, 'tolist') else v\n"
        f"done = await aioca.connect({address!r}, timeout={SEARCH_TIMEOUT_S}, throw=False)\n"
        "out['connected'] = done.ok\n"
        "if out['connected']:\n"
        f"    out['before'] = plain({read})\n"
        f"    put = await aioca.caput({address!r}, {value!r}, wait=True, timeout=10.0, "
        "throw=False)\n"
        "    out['put'] = put.ok\n"
        "    if not put.ok:\n"
        "        out['error'] = str(put)\n"
        f"    out['after'] = plain({read})\n",
    )


def _ca_found(port: int, address: str) -> bool:
    """Whether a Channel Access search for *address* finds a PV within the bound."""
    report = _ca_child(
        port,
        f"done = await aioca.connect({address!r}, timeout={SEARCH_TIMEOUT_S}, throw=False)\n"
        "out['connected'] = done.ok\n",
    )
    return bool(report["connected"])


@contextlib.contextmanager
def _pva(port: int) -> Iterator[Any]:
    """A p4p client context that searches the container on *port* alone.

    p4p reads the environment when a context is built, so the context is built
    inside the patched environment.
    """
    from p4p.client.thread import Context

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("EPICS_PVA_NAME_SERVERS", f"127.0.0.1:{port}")
        patch.setenv("EPICS_PVA_AUTO_ADDR_LIST", "NO")
        patch.setenv("EPICS_PVA_ADDR_LIST", "")
        ctx = Context("pva")
        try:
            yield ctx
        finally:
            ctx.close()


def _pva_get(port: int, address: str) -> Any:
    """*address*'s value over PVAccess, unwrapped to a plain Python value."""
    with _pva(port) as ctx:
        value = ctx.get(address, timeout=PVA_TIMEOUT_S)
    return value.raw.value if hasattr(value, "raw") else value


def _rpc(port: int, verb: str, **fields: Any) -> Any:
    """One model RPC call; its result, or :class:`ModelRpcError` with the refusal."""
    from osprey.services.virtual_accelerator.serving.model_rpc import (
        RPC_PV,
        RPC_TIMEOUT_S,
        build_request,
        parse_reply,
    )

    with _pva(port) as ctx:
        return parse_reply(ctx.rpc(RPC_PV, build_request(verb, **fields), timeout=RPC_TIMEOUT_S))


def _unchanged(before: Any, after: Any) -> bool:
    """Whether a value read after a refused put is the one read before it.

    Every name is held exact: the container serves the demo view in the suite
    scenario, which serves its monitors without their declared motion, so
    nothing moves between reads.
    """
    if isinstance(before, float) and isinstance(after, float):
        return after == pytest.approx(before, rel=1e-9, abs=1e-12)
    return bool(after == before)


# ---------------------------------------------------------------------------
# The legs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("address", sorted(REFUSED_PUTS))
def test_a_ca_put_to_a_name_the_view_does_not_write_is_refused(
    served: Served, address: str
) -> None:
    report = _ca_put(served.ca, address, REFUSED_PUTS[address])

    assert report["connected"], f"{address} is not served"
    assert report["after"] != REFUSED_PUTS[address], report
    assert _unchanged(report["before"], report["after"]), report


@pytest.mark.parametrize("address", sorted(REFUSED_PUTS))
def test_a_pva_put_to_a_name_the_view_does_not_write_is_refused(
    served: Served, address: str
) -> None:
    from p4p.client.thread import RemoteError

    before = _pva_get(served.pva, address)
    with _pva(served.pva) as ctx, pytest.raises(RemoteError):
        ctx.put(address, REFUSED_PUTS[address], timeout=PVA_TIMEOUT_S)
    after = _pva_get(served.pva, address)

    assert _unchanged(before, after), (before, after)


def test_a_fault_is_a_model_variable_and_no_ca_name(served: Served) -> None:
    held = _rpc(served.pva, "get", names=[FAULT_NAME])

    assert FAULT_NAME in held, held
    assert not _ca_found(served.ca, FAULT_NAME)


def test_no_reset_control_pv_is_served_on_ca(served: Served) -> None:
    assert _ca_found(served.ca, PROBE_CHANNEL)
    assert not _ca_found(served.ca, RESET_CONTROL_NAME)


def test_no_reset_control_pv_is_served_on_pva(served: Served) -> None:
    with _pva(served.pva) as ctx, pytest.raises(TimeoutError):
        ctx.get(RESET_CONTROL_NAME, timeout=SEARCH_TIMEOUT_S)


def test_an_out_of_band_ca_put_is_refused_and_not_clamped(served: Served) -> None:
    report = _ca_put(served.ca, BANDED_SETPOINT, OUT_OF_BAND_VALUE)

    assert report["connected"], f"{BANDED_SETPOINT} is not served"
    assert report["after"] != pytest.approx(BAND_HIGH), report
    assert _unchanged(report["before"], report["after"]), report


def test_an_out_of_band_pva_put_is_refused_and_not_clamped(served: Served) -> None:
    from p4p.client.thread import RemoteError

    before = _pva_get(served.pva, BANDED_SETPOINT)
    with _pva(served.pva) as ctx, pytest.raises(RemoteError):
        ctx.put(BANDED_SETPOINT, OUT_OF_BAND_VALUE, timeout=PVA_TIMEOUT_S)
    after = _pva_get(served.pva, BANDED_SETPOINT)

    assert _unchanged(before, after), (before, after)


def test_an_rpc_set_without_a_model_write_token_is_refused(served: Served) -> None:
    from osprey.services.virtual_accelerator.serving.model_rpc import ModelRpcError
    from osprey.services.virtual_accelerator.serving.model_surface import WRITES_DISABLED

    before = _rpc(served.pva, "get", names=[FAULT_NAME])[FAULT_NAME]
    with pytest.raises(ModelRpcError, match=WRITES_DISABLED):
        _rpc(
            served.pva,
            "set",
            values={FAULT_NAME: before + FAULT_VALUE_M},
            token=PRESENTED_TOKEN,
        )
    after = _rpc(served.pva, "get", names=[FAULT_NAME])[FAULT_NAME]

    assert after == before


# ---------------------------------------------------------------------------


def test_this_module_collects_its_whole_suite(request: pytest.FixtureRequest) -> None:
    """Vacuous-green guard: an empty or half-collected module fails here."""
    assert_module_collected(request, __file__, MIN_COLLECTED_TESTS)
