"""Text a deployment repo or an agent session is handed names things that exist.

The templates under ``src/osprey/templates`` and the strings ``osprey init``
writes are read by an operator in their own repository, or by the agent in
every web-terminal session. Neither reader can check a sentence against the
code, so a variable nothing reads or a list of write-armed tiers that left one
out is followed as written. Each test below holds one such class.
"""

from __future__ import annotations

import re
from pathlib import Path

from tests.docs.test_environment_variable_page import _REPO_ROOT

_SRC = _REPO_ROOT / "src" / "osprey"
_TEMPLATES = _SRC / "templates"
_PRESETS = _SRC / "profiles" / "presets"


def _rel(path: Path) -> str:
    return path.relative_to(_REPO_ROOT).as_posix()


def test_every_variable_the_env_example_offers_is_read() -> None:
    """A ``NAME=`` line the template spells itself names a variable some module reads."""
    template = _TEMPLATES / "project" / "env.example.j2"
    names = re.findall(r"^#?\s?([A-Z][A-Z0-9_]+)=", template.read_text(encoding="utf-8"), re.M)
    readers = "".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for root in (_SRC, _REPO_ROOT / "packages")
        for path in root.rglob("*")
        if path.is_file() and path != template and path.suffix in {".py", ".j2", ".sh", ".yml"}
    )
    unread = [name for name in names if not re.search(rf"\b{name}\b", readers)]
    assert not unread, f"{_rel(template)} offers variables nothing reads: {unread}"


def test_the_demo_context_names_every_tier_that_can_write() -> None:
    """The sentence telling the agent who may write lists the write-armed tiers."""
    context = _TEMPLATES / "apps" / "demo" / "agent" / "context" / "base.md"
    prose = " ".join(context.read_text(encoding="utf-8").split()).replace("-", "")
    sentence = re.search(r"[^.]*\bcan execute writes\b", prose)
    assert sentence, f"{_rel(context)} no longer says which tiers can execute writes"
    armed = [
        tier.stem
        for tier in sorted((_PRESETS / "tiers").glob("*.yml"))
        if re.search(r"^\s+control_system\.writes: (?:asked|allowed)\b", tier.read_text(), re.M)
    ]
    assert armed, "no tier preset is write-armed"
    unnamed = [tier for tier in armed if tier.replace("-", "") not in sentence.group(0)]
    assert not unnamed, f"{_rel(context)} leaves out write-armed tiers: {unnamed}"
