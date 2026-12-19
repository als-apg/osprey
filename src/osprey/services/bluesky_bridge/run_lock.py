"""A Bluesky plan holds its target's run lock from its first write to its end.

The queueserver worker appends :func:`run_lock_preprocessor` to its RunEngine's
preprocessors (``qserver_startup.build_namespace``), so every plan the worker
executes runs through it, whatever started it: the bridge, a panel or an armed
queue. The preview walk calls the plan functions directly and never meets it.

At the first message that writes (:func:`plan_writes.message_writes`) the plan
takes :func:`osprey_connectors.run_lock.lock` on the lane's target, as
:data:`osprey_connectors.run_lock.BLUESKY_PLAN_TOOL`, for the owner the plan
wrapper bound. Another holder, a script or a pyAML measurement on that target,
makes the plan fail with :class:`~osprey_connectors.run_lock.OspreyRunBusy`
before that message reaches the RunEngine, so nothing is written. The plan
then keeps the lock until the RunEngine is done with it (:func:`attach`): a
paused plan keeps it, and the RunEngine's return to idle after the plan's own
return, a stop, an abort, a halt or a failure releases it, after the
RunEngine's own stop of what the plan moved.

A plan that writes nothing never takes the lock. A read-only run takes none
either; the connector refuses its writes in its own words.

Imports nothing from bluesky: the worker reads messages by attribute.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Generator
from typing import Any

from osprey.services.bluesky_bridge.plan_writes import message_writes

logger = logging.getLogger("osprey.services.bluesky_bridge.run_lock")


def _close_quietly(plan: Any) -> None:
    close = getattr(plan, "close", None)
    if callable(close):
        with contextlib.suppress(Exception):
            close()


def _enter_lock(target: str, stack: contextlib.ExitStack) -> None:
    """Take *target*'s run lock onto *stack* as a Bluesky plan of the bound owner.

    Raises:
        OspreyRunBusy: Another run holds the target.
        GuardedRunDirError: The guarded-run directory cannot be used.
    """
    from osprey_connectors.posture_store import current_owner
    from osprey_connectors.run_lock import (
        BLUESKY_PLAN_TOOL,
        ActionContext,
        guarded_run_target,
        lock,
        target_limits_off,
    )

    name = guarded_run_target(target)
    acting = current_owner()
    context = ActionContext(
        target=name,
        owner=acting if isinstance(acting, str) else None,
        approved_target=name,
        limits_off=target_limits_off(name),
        tool=BLUESKY_PLAN_TOOL,
    )
    stack.enter_context(lock(name, context=context))


def holding_run_lock(
    target: str, plan: Any, *, held_on: contextlib.ExitStack | None = None
) -> Generator[Any, Any, Any]:
    """Forward *plan* as ``yield from plan`` would, holding *target*'s run lock from its first write.

    The lock is taken before the first message that writes is yielded; a
    refusal to take it closes *plan* and is raised out of this generator,
    never thrown into *plan*, so a plan body cannot catch it and write.
    Replies, thrown exceptions and ``close`` are forwarded as ``yield from``
    forwards them, and the plan's return value is this generator's.

    The lock is entered onto *held_on* and released when its owner closes it
    (:class:`RunEngineHold` closes it when the RunEngine is done with the
    plan). Without one it is released when this generator ends, however it
    ends.
    """
    from osprey_connectors.posture_env import is_readonly_run

    iterator = iter(plan)
    with contextlib.ExitStack() as own:
        stack = own if held_on is None else held_on
        held = is_readonly_run()

        def checked(message: Any) -> Any:
            nonlocal held
            if not held and message_writes(message):
                try:
                    _enter_lock(target, stack)
                except BaseException:
                    _close_quietly(iterator)
                    raise
                held = True
            return message

        try:
            message = next(iterator)
        except StopIteration as stop:
            return stop.value
        while True:
            outgoing = checked(message)
            try:
                reply = yield outgoing
            except GeneratorExit:
                close = getattr(iterator, "close", None)
                if callable(close):
                    close()
                raise
            except BaseException as exc:
                throw = getattr(iterator, "throw", None)
                if throw is None:
                    raise
                try:
                    message = throw(exc)
                except StopIteration as stop:
                    return stop.value
            else:
                try:
                    message = next(iterator) if reply is None else iterator.send(reply)
                except StopIteration as stop:
                    return stop.value


#: The RunEngine states in which it is done with a plan. It enters ``idle``
#: only after its own cleanup: the ``stop()`` of every object the plan moved,
#: which writes a positioner's stop command when a move was left unfinished.
#: ``panicked`` ends the RunEngine itself.
_DONE_STATES = frozenset({"idle", "panicked"})


class RunEngineHold:
    """A plan's run lock, released when the RunEngine is done with the plan.

    The plan generator ends before the RunEngine's cleanup, and that cleanup
    can write: ``RunEngine._run`` calls ``stop()`` on every object the plan
    set, and a positioner left mid-move by a halt writes its stop command
    there. Holding the lock until the RunEngine's state is done keeps those
    writes under it.
    """

    def __init__(self) -> None:
        self.stack = contextlib.ExitStack()

    def on_state(self, new_state: Any) -> None:
        """Release the lock when *new_state* is one in which the RunEngine is done."""
        if str(new_state) in _DONE_STATES:
            self.stack.close()


def attach(run_engine: Any, target: str) -> RunEngineHold:
    """Make every plan *run_engine* executes hold *target*'s run lock from its first write.

    Appends the preprocessor and chains the RunEngine's ``state_hook``, so the
    lock is released only once the RunEngine is done with the plan. A
    ``state_hook`` already set is still called, after the release.
    """
    hold = RunEngineHold()
    previous = getattr(run_engine, "state_hook", None)

    def state_hook(new_state: Any, old_state: Any) -> None:
        try:
            hold.on_state(new_state)
        finally:
            if previous is not None:
                previous(new_state, old_state)

    run_engine.state_hook = state_hook
    run_engine.preprocessors.append(run_lock_preprocessor(target, held_on=hold.stack))
    return hold


def run_lock_preprocessor(
    target: str, *, held_on: contextlib.ExitStack | None = None
) -> Callable[[Any], Generator[Any, Any, Any]]:
    """The RunEngine preprocessor that runs every plan under :func:`holding_run_lock` on *target*."""

    def preprocess(plan: Any) -> Generator[Any, Any, Any]:
        return holding_run_lock(target, plan, held_on=held_on)

    return preprocess
