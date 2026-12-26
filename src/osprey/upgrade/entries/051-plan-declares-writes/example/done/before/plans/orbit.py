"""Reads the orbit once."""

import bluesky.plan_stubs as bps
from pydantic import BaseModel

from osprey.services.bluesky_bridge.plan_fields import ReadableChannels

PLAN_METADATA = {
    "name": "orbit",
    "description": "Read the orbit once.",
    "writes": False,
}


class PARAMS(BaseModel):
    monitors: ReadableChannels


def build_plan(devices, params):
    yield from bps.open_run()
    yield from bps.trigger_and_read([devices[name] for name in params.monitors])
    yield from bps.close_run()
