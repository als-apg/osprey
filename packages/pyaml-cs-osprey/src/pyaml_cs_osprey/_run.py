"""The process's pyAML run: where a pyAML write is accepted and recorded.

A pyAML write is an ordinary checked connector write
(``osprey.runtime.write_channel`` / ``write_channels``). :func:`write` is the
one place it is admitted: only while a run is open in this process and the
process holds its target's run lock under a context the executor admitted for
one of :data:`ADMITTED_TOOLS`, ``pyaml_measure`` or ``pyaml_apply``. Anywhere
else, ``execute`` included,
it is refused as :data:`OUTSIDE_A_RUN` and nothing is read or written. The
executor writes the admitted tool into the sandbox wrapper; the script does not
choose it. Code in the sandbox shares this process, so the check keeps pyAML
writes on the measurement path; it is not a defence against code written to
get around it.

A run is opened by :func:`opened` under the lock the process holds, on that
lock's target; with no lock held there is no run. The run lists, in memory for
the call's result, each address's value before its first write. An address is
listed unless the runtime showed its write never went out (no attempt, or
``refused``); a write whose outcome is unknown is listed. The run writes nothing
back itself. A tool may: pyAML's own measurement tools put the setpoint they
were stepping back when they stop or fail. So the run also
keeps the value each listed address was last written, and :func:`restored`
names the addresses whose last write put back the value before the call.

The run belongs to the process, not to the thread that opened it: a
``run_tool`` on any thread joins the one run, and the last one to leave ends
it. Its abort flag is a :class:`threading.Event`, so a ``SIGINT`` handler sets
it without taking :data:`_GUARD`, and every thread reads it.

A forked child starts with no run.
"""

from __future__ import annotations

import contextlib
import math
import numbers
import os
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import osprey.runtime
from osprey_connectors.run_lock import held_context
from pyaml_cs_osprey.errors import OspreyWriteRefused

#: Why a device write outside a ``pyaml_measure`` or ``pyaml_apply`` run is refused.
OUTSIDE_A_RUN = "pyAML writes run only inside pyaml_measure or pyaml_apply"

#: The executor tool that steps setpoints for a measurement.
MEASURE_TOOL = "pyaml_measure"

#: The executor tool that writes a computed correction.
APPLY_TOOL = "pyaml_apply"

#: The executor tools whose run lock context admits a pyAML write.
ADMITTED_TOOLS: frozenset[str] = frozenset({MEASURE_TOOL, APPLY_TOOL})

#: How close a written value is to the value before the call to count as that
#: value written back: the rounding of one unit conversion there and back,
#: relative to the value or to the furthest the run wrote the address from it,
#: whichever is larger, so a setpoint that held zero has a band too. For
#: addresses named to :func:`written_as_one` the furthest is that of any of them.
RESTORED_REL_TOL = 1e-9

#: Each address named to :func:`written_as_one`, with the addresses it is written with.
_VECTORS: dict[str, frozenset[str]] = {}

#: Stands for the last value of an address whose latest write has an unknown outcome.
_UNKNOWN: Any = object()

#: Held across one write's read, write and record, and over every change of
#: :data:`_RUN`. Nothing taken under it takes it again.
_GUARD = threading.Lock()


@dataclass
class _PyamlRun:
    """The ``run_tool`` calls in progress in this process.

    Attributes:
        target: The control target whose run lock the run holds.
        moved: Each address's value before its first write, in the order the
            writes were made. An address is listed unless the runtime showed
            its write never went out.
        last: The value each listed address was last written, or
            :data:`_UNKNOWN` when that write raised or its outcome is unknown.
        reach: The furthest each listed address was written from its value
            before the call, over the writes that went out as numbers.
        abort: A Ctrl-C asked every tool of the run to stop.
        depth: How many ``run_tool`` calls are inside the run.
    """

    target: str
    moved: dict[str, Any] = field(default_factory=dict)
    last: dict[str, Any] = field(default_factory=dict)
    reach: dict[str, float] = field(default_factory=dict)
    abort: threading.Event = field(default_factory=threading.Event)
    depth: int = 0


#: The process's run, ``None`` when no ``run_tool`` call is in progress.
_RUN: _PyamlRun | None = None


@contextlib.contextmanager
def opened() -> Iterator[None]:
    """Be inside the process's run for the body, opening it when none is.

    The run is on the target of the run lock the process holds. Opening it
    admits nothing: :func:`write` decides each write.

    Raises:
        OspreyWriteRefused: The process holds no run lock, or holds one taken
            without a context (:data:`OUTSIDE_A_RUN`); no run was opened.
        RuntimeError: The process's run is on another target.
    """
    global _RUN
    context = held_context()
    if context is None:
        raise OspreyWriteRefused(OUTSIDE_A_RUN)
    target = context.target
    with _GUARD:
        run = _RUN
        if run is None:
            run = _RUN = _PyamlRun(target=target)
        elif run.target != target:
            raise RuntimeError(
                f"a pyAML run on {run.target} is in progress; it cannot open one on {target}"
            )
        run.depth += 1
    try:
        yield
    finally:
        with _GUARD:
            run.depth -= 1
            if run.depth == 0 and _RUN is run:
                _RUN = None
                _VECTORS.clear()


def written_as_one(addresses: Iterable[str]) -> None:
    """Name setpoints one conversion writes together, for the process's next run.

    The supplies of a combined-function magnet are one vector: a set of one
    strength writes them all, and the rounding of each is that of the largest
    step among them, so a supply the conversion leaves where it was is written
    at that rounding and not at its own. :func:`restored` judges each address
    named here against the furthest the run wrote any of them. The naming
    lasts until the process's run closes.

    Args:
        addresses: The addresses of one vector.
    """
    vector = frozenset(str(address) for address in addresses)
    with _GUARD:
        for address in vector:
            _VECTORS[address] = _VECTORS.get(address, frozenset()) | vector


def request_abort() -> bool:
    """Ask every tool of the process's run to stop; whether a run is open."""
    run = _RUN
    if run is None:
        return False
    run.abort.set()
    return True


def abort_requested() -> bool:
    """Whether a Ctrl-C asked the process's run to stop."""
    run = _RUN
    return run is not None and run.abort.is_set()


def moved() -> dict[str, Any]:
    """A copy of what the process's run moved.

    Each address whose write may have gone out, with its value before its
    first write.
    """
    with _GUARD:
        run = _RUN
        return {} if run is None else dict(run.moved)


def restored() -> tuple[str, ...]:
    """The addresses of :func:`moved` whose last write put back the value before the call.

    In the order of :func:`moved`. An address counts only when its last write
    went out without raising and wrote a number within
    :data:`RESTORED_REL_TOL` of the value read before its first write, taken
    of that value or of the furthest the run wrote the address, or an address
    named with it to :func:`written_as_one`, from it. Every
    other address of :func:`moved` is where the run left it, or unknown.
    """
    with _GUARD:
        run = _RUN
        if run is None:
            return ()
        return tuple(
            address
            for address, before in run.moved.items()
            if _same(run.last.get(address, _UNKNOWN), before, _reach(run, address))
        )


def _reach(run: _PyamlRun, address: str) -> float:
    """The furthest the run wrote ``address``, or any address of its vector, from before."""
    return max(run.reach.get(member, 0.0) for member in {address, *_VECTORS.get(address, ())})


def _number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, numbers.Real)


def _same(written: Any, before: Any, reach: float) -> bool:
    """Whether ``written`` is the number ``before``, to within rounding.

    ``reach`` is the furthest the run wrote the address from ``before``: the
    rounding of a step and back is of the step's size, not of a value at zero.
    """
    if not (_number(written) and _number(before)):
        return False
    return math.isclose(
        float(written),
        float(before),
        rel_tol=RESTORED_REL_TOL,
        abs_tol=RESTORED_REL_TOL * reach,
    )


def write(
    values: Mapping[str, Any],
    write: Callable[..., object],
    map_write: Callable[[Exception], Exception],
    *,
    map_read: Callable[[Exception, list[str]], Exception],
    confirm: bool | None,
) -> None:
    """Write ``values`` inside an admitted run only, recording what moved.

    The addresses not yet listed are read in one ``read_channels`` call before
    the write and listed with that value before the write is called. Once the
    call ends, an address is taken off the list only when the runtime showed
    its write never went out (no attempt, or ``refused``), whether or not the
    call raised. An escape anywhere after the read, the write still running or
    the list half pruned, leaves every address not yet taken off listed. An
    escape that is not an ``Exception`` propagates unchanged. An address
    already listed keeps its first value. Each address whose write may have
    gone out also has its last written value kept, for :func:`restored`.

    Args:
        values: Every address the write touches, with the value it writes.
        write: The runtime write. It is called with ``confirm=confirm`` when
            ``confirm`` is given and with no keyword otherwise, so each channel
            resolves its own confirm default.
        map_write: Maps an exception ``write`` raised onto the exception raised
            in its place.
        map_read: Maps an exception the pre-write read raised, with the
            addresses asked for, onto the exception raised in its place.
        confirm: Passed to ``write`` when not ``None``.

    Raises:
        OspreyWriteRefused: No run is open, or the process's run lock is not
            held under a context admitted for one of :data:`ADMITTED_TOOLS`
            on the run's target (:data:`OUTSIDE_A_RUN`, naming the first address);
            nothing was read or written.
        Exception: ``map_read``'s mapping of a read failure, with nothing
            written, or ``map_write``'s mapping of a write failure.
    """
    addresses = list(values)
    context = held_context()
    with _GUARD:
        run = _RUN
        if (
            run is None
            or context is None
            or context.tool not in ADMITTED_TOOLS
            or context.target != run.target
        ):
            raise OspreyWriteRefused(OUTSIDE_A_RUN, addresses[0] if addresses else None)
        missing = [address for address in dict.fromkeys(addresses) if address not in run.moved]
        pending: dict[str, Any] = {}
        if missing:
            try:
                pending = dict(zip(missing, osprey.runtime.read_channels(missing), strict=True))
            except Exception as exc:
                raise map_read(exc, list(addresses)) from exc
        run.moved.update(pending)
        raised: BaseException | None = None
        with osprey.runtime.record_writes() as records:
            try:
                write(**({} if confirm is None else {"confirm": confirm}))
            except Exception as exc:
                raised = exc
                raise map_write(exc) from exc
            except BaseException as exc:
                raised = exc
                raise
            finally:
                for address in addresses:
                    if not _moved(address, records, raised):
                        if address in pending:
                            del run.moved[address]
                    elif raised is None and _went_out(address, records):
                        run.last[address] = values[address]
                        before = run.moved[address]
                        if _number(values[address]) and _number(before):
                            away = abs(float(values[address]) - float(before))
                            if math.isfinite(away):
                                run.reach[address] = max(run.reach.get(address, 0.0), away)
                    else:
                        run.last[address] = _UNKNOWN


def _moved(address: str, records: Sequence[tuple[str, str]], raised: BaseException | None) -> bool:
    """Whether ``address``'s write may have put its value on the control system.

    An escape that is not an ``Exception``, such as a ``KeyboardInterrupt``
    while the write keeps running elsewhere, keeps every address, failing
    closed: the write may still go out. Otherwise the runtime's phases alone
    decide: ``sent`` or ``landed`` moved it, ``refused`` and no ``attempt``
    mean it never went out, and an ``attempt`` with no later phase is an
    unknown outcome, kept.
    """
    if raised is not None and not isinstance(raised, Exception):
        return True
    if _went_out(address, records):
        return True
    phases = {phase for recorded, phase in records if recorded == address}
    if "refused" in phases:
        return False
    return "attempt" in phases


def _went_out(address: str, records: Sequence[tuple[str, str]]) -> bool:
    """Whether the runtime reported ``address``'s write ``sent`` or ``landed``."""
    return any(recorded == address and phase in {"sent", "landed"} for recorded, phase in records)


def _reset() -> None:
    """Give a forked child no run and a guard of its own."""
    global _GUARD, _RUN
    _GUARD = threading.Lock()
    _RUN = None


os.register_at_fork(after_in_child=_reset)
