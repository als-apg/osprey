"""A Bluesky plan holds its target's run lock from its first write to its end.

The queueserver worker appends :func:`run_lock_preprocessor` to its RunEngine's
preprocessors (``qserver_startup.build_namespace``), so every plan the worker
executes runs through it, whatever started it: the bridge, a panel or an armed
queue. The preview walk calls the plan functions directly and never meets it.

At the first message that writes (:func:`plan_writes.message_writes`) the plan
takes :func:`osprey.runtime.guarded_run.lock` on the lane's target, as
:data:`osprey.runtime.guarded_run.BLUESKY_PLAN_TOOL`, for the owner the plan
wrapper bound. Another holder, a script or a pyAML measurement on that target,
makes the plan fail with :class:`~osprey.runtime.guarded_run.OspreyRunBusy`
before that message reaches the RunEngine, so nothing is written. The plan
then keeps the lock until it ends: a paused plan keeps it, and its own return,
a stop, an abort, a halt or a failure releases it.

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
    from osprey.runtime.guarded_run import (
        BLUESKY_PLAN_TOOL,
        ActionContext,
        guarded_run_target,
        lock,
        target_limits_off,
    )
    from osprey_connectors.posture_store import NO_OWNER, current_owner

    name = guarded_run_target(target)
    acting = current_owner()
    context = ActionContext(
        target=name,
        owner=None if acting is NO_OWNER else acting,
        approved_target=name,
        limits_off=target_limits_off(name),
        tool=BLUESKY_PLAN_TOOL,
    )
    stack.enter_context(lock(name, context=context))


def holding_run_lock(target: str, plan: Any) -> Generator[Any, Any, Any]:
    """Forward *plan* as ``yield from plan`` would, holding *target*'s run lock from its first write.

    The lock is taken before the first message that writes is yielded; a
    refusal to take it closes *plan* and is raised out of this generator,
    never thrown into *plan*, so a plan body cannot catch it and write. The
    lock is released when this generator ends, however it ends. Replies,
    thrown exceptions and ``close`` are forwarded as ``yield from`` forwards
    them, and the plan's return value is this generator's.
    """
    from osprey_connectors.posture_env import is_readonly_run

    iterator = iter(plan)
    with contextlib.ExitStack() as stack:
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


def run_lock_preprocessor(target: str) -> Callable[[Any], Generator[Any, Any, Any]]:
    """The RunEngine preprocessor that runs every plan under :func:`holding_run_lock` on *target*."""

    def preprocess(plan: Any) -> Generator[Any, Any, Any]:
        return holding_run_lock(target, plan)

    return preprocess
