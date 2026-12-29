"""The ``User:`` lines on the multi-user page are the lines the hook says.

``how-to/web-terminal/multi-user/index.rst`` shows a roster entry and the line
a session then starts with, on the person's own login and on a shared login,
known and not known. Each shown line is rebuilt here from that entry's facts
through the panels-context hook, so the page cannot drift from what the
assistant is told.
"""

from __future__ import annotations

import json

import yaml

from tests.docs.test_web_terminal_quoted_strings import _MULTI_USER, _block_with
from tests.hooks.conftest import import_hook

panels = import_hook("osprey_panels_context")

_OPS = {"name": "ops", "display_name": "Operations"}


def _alice() -> dict:
    snippet = yaml.safe_load(_block_with(_MULTI_USER, "yaml", "description: accelerator"))
    (entry,) = snippet["modules.web_terminals"]["users"]
    return entry


def _shown(needle: str) -> str:
    return _block_with(_MULTI_USER, "text", needle).strip()


def test_the_own_login_line_is_what_the_hook_says() -> None:
    alice = _alice()
    env = {
        "OSPREY_TERMINAL_USER": alice["name"],
        "OSPREY_TERMINAL_PERSON": alice["display_name"],
        "OSPREY_TERMINAL_DESCRIPTION": alice["description"],
    }

    assert panels._build_user_line(env) == _shown("injector lead.")


def test_the_shared_login_line_is_what_the_hook_says() -> None:
    stamp = {"login": _OPS, "person": _alice()}

    line = panels._build_user_line({"OSPREY_SIGNED_IN": json.dumps(stamp)})

    assert line == _shown("who started this session")


def test_the_not_known_line_is_what_the_hook_says() -> None:
    stamp = {"login": _OPS, "person": None}

    line = panels._build_user_line({"OSPREY_SIGNED_IN": json.dumps(stamp)})

    assert line == _shown("not known from the roster")
