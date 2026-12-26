"""Every ``apps/<name>/app.yml`` that declares no contract number.

Which number an application declares is the build's to judge, not this entry's.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_APPS_DIR = "apps"
_MANIFEST = "app.yml"
_KEY = "contract"
_NOT_APPS = ("__pycache__",)

#: The key at the start of a line of a file that does not parse.
_DECLARED = re.compile(r"""^["']?contract["']?\s*:\s*\d+\s*(?:#.*)?$""", re.MULTILINE)


def remaining(root: Path) -> list[str]:
    directory = root / _APPS_DIR
    if not directory.is_dir():
        return []
    left: list[str] = []
    for app in sorted(directory.iterdir()):
        path = app / _MANIFEST
        if app.name.startswith(".") or app.name in _NOT_APPS or not path.is_file():
            continue
        ask = _ask(path.read_bytes().replace(b"\0", b"").decode("utf-8", errors="ignore"))
        if ask is not None:
            left.append(f"`{_APPS_DIR}/{app.name}/{_MANIFEST}` {ask}")
    return left


def _ask(text: str) -> str | None:
    """What is left to do in one manifest, or ``None`` when it declares a number."""
    check = "check the application against contract 1, then add `contract: 1`."
    try:
        document = yaml.safe_load(text)
    except _UNREADABLE:
        if _DECLARED.search(text):
            return None
        return f"is not valid YAML and declares no `{_KEY}`: repair it, {check}"
    if not isinstance(document, dict) or _KEY not in document:
        return f"declares no `{_KEY}`: {check}"
    if type(document[_KEY]) is not int:
        return f"declares a `{_KEY}` that is not a whole number: {check.replace('add', 'write')}"
    return None
