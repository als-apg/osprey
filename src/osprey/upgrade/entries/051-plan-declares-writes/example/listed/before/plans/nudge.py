"""Moves one corrector to a value."""

import bluesky.plan_stubs as bps
from pydantic import BaseModel

from osprey.services.bluesky_bridge.plan_fields import MovableChannel

PLAN_METADATA = {
    "name": "nudge",
    "description": "Move one corrector to a value.",
    "writes": False,
}


class PARAMS(BaseModel):
    corrector: MovableChannel
    value: float


def build_plan(devices, params):
    yield from bps.open_run()
    yield from bps.mv(devices[params.corrector], params.value)
    yield from bps.close_run()
