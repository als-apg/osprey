"""Every WebSocket the source opens is dialled without the environment's proxy."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import osprey
from osprey.utils.websocket_dial import DirectConnect

_SOURCE = Path(osprey.__file__).parent

#: The files that may take ``connect`` from ``websockets``. The Slack bridge dials
#: Slack itself, off site, and states ``proxy`` from ``BRIDGE_TRUST_ENV`` as its
#: HTTP client does (``tests/bridges/slack/test_socket.py``).
_DIALS = {
    "utils/websocket_dial.py",
    "bridges/slack/socket.py",
    "bridges/slack/__main__.py",
}

#: The names ``websockets`` opens a connection by.
_CONNECTS = {"connect", "unix_connect"}


def _takes_connect(source: str) -> bool:
    """Whether *source* takes a connect from ``websockets``, imported or by attribute."""
    tree = ast.parse(source)
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "websockets":
            if any(name.name in _CONNECTS for name in node.names):
                return True
            modules |= {name.asname or name.name for name in node.names}
        elif isinstance(node, ast.Import):
            modules |= {
                name.asname or "websockets"
                for name in node.names
                if name.name.split(".")[0] == "websockets"
            }
    return any(
        isinstance(node, ast.Attribute)
        and node.attr in _CONNECTS
        and ast.unparse(node.value).split(".")[0] in modules
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize(
    ("source", "takes"),
    [
        ("import websockets\nwebsockets.connect(u)", True),
        ("import websockets.asyncio.client\nwebsockets.asyncio.client.connect(u)", True),
        ("import websockets as ws\nws.connect(u)", True),
        ("from websockets import connect as dial", True),
        ("from websockets.sync.client import connect", True),
        ("from websockets.asyncio import client\nclient.connect(u)", True),
        ("from websockets.exceptions import ConnectionClosed", False),
        ("import zmq\nzmq.connect(u)", False),
    ],
)
def test_the_guard_sees_every_spelling(source: str, takes: bool) -> None:
    assert _takes_connect(source) is takes


def test_no_other_file_dials_a_websocket_itself() -> None:
    found = {
        str(path.relative_to(_SOURCE))
        for path in _SOURCE.rglob("*.py")
        if "websockets" in (text := path.read_text(encoding="utf-8")) and _takes_connect(text)
    }
    assert found == _DIALS


def test_no_caller_can_ask_for_a_proxy() -> None:
    assert DirectConnect("ws://127.0.0.1:9/", follow_redirects=True).proxy is None
    with pytest.raises(TypeError):
        DirectConnect("ws://127.0.0.1:9/", follow_redirects=True, proxy=True)


def test_a_redirect_is_followed_only_when_asked() -> None:
    """Building a connect opens nothing until it is awaited."""
    from websockets.datastructures import Headers
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    moved = InvalidStatus(Response(302, "Found", Headers(Location="ws://elsewhere.example/")))
    refusing = DirectConnect("ws://127.0.0.1:9/", follow_redirects=False)
    following = DirectConnect("ws://127.0.0.1:9/", follow_redirects=True)
    assert refusing.process_redirect(moved) is moved
    assert following.process_redirect(moved) == "ws://elsewhere.example/"
