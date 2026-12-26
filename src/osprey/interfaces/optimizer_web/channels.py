"""Serves the deployment's channel list to the panel, for suggestions.

``osprey build`` writes ``channels.json``, a sorted array of channel addresses,
and the compose file mounts it beside the config ``CONFIG_FILE`` names. It is
mounted only when the build wrote one, so a missing file is a 404: this
deployment has no channel list, and the panel offers no suggestions.

The browser keeps the list and asks each time whether it changed (an ETag over
the file); the rest of what the sidecar serves is never cached.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, Response

router = APIRouter()


@router.get("/channels")
def get_channels(request: Request) -> Response:
    """The channel list as the build wrote it, or 304 when the browser's copy is current."""
    path = Path(os.environ.get("CONFIG_FILE", "config.yml")).parent / "channels.json"
    try:
        payload = path.read_bytes()
    except OSError:
        raise HTTPException(status_code=404, detail="channel list not available") from None

    etag = f'"{hashlib.sha256(payload).hexdigest()}"'
    headers = {"Cache-Control": "no-cache", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=payload, media_type="application/json", headers=headers)
