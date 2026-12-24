"""What the two servers of the write path share. Needs the extra ``write-servers``."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import TypeVar

import uvicorn
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import Response

from osprey_connectors.v2.record import Record

__all__ = ["body", "json_route", "serve", "settings"]

_RecordT = TypeVar("_RecordT", bound=Record)

_MAX_BODY_BYTES = 1024 * 1024


async def body(request: Request) -> bytes:
    held = bytearray()
    stream: AsyncIterator[bytes] = request.stream()
    async for chunk in stream:
        held += chunk
        if len(held) > _MAX_BODY_BYTES:
            raise HTTPException(413)
    return bytes(held)


def json_route(
    kind: type[_RecordT], answer: Callable[[_RecordT], Awaitable[Record]]
) -> Callable[[Request], Awaitable[Response]]:
    """Answer one record with another."""

    async def route(request: Request) -> Response:
        try:
            asked = kind.model_validate_json(await body(request))
        except ValidationError as e:
            raise HTTPException(422, str(e)) from None
        said = await answer(asked)
        return Response(said.model_dump_json(), media_type="application/json")

    return route


def settings(kind: type[_RecordT], path: Path) -> _RecordT:
    return kind.model_validate_json(path.read_bytes())


def serve(app: Starlette, host: str, port: int, certificate: Path | None, key: Path | None) -> None:
    uvicorn.run(app, host=host, port=port, ssl_certfile=certificate, ssl_keyfile=key)
