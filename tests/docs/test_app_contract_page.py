"""The application-contract reference page against the number the code implements.

``reference/contracts/app-contract.rst`` is the one place the bump rule and the
history of contract numbers are written. These tests hold its history table to
:data:`osprey.apps.contract.APP_CONTRACT` and the refusal's link to the page.
"""

from __future__ import annotations

import re
from pathlib import Path

from osprey.apps.contract import APP_CONTRACT
from osprey.docs_links import APP_CONTRACT_URL

_DOCS = Path(__file__).resolve().parents[2] / "docs" / "source"
_CONTRACTS = _DOCS / "reference" / "contracts"
_PAGE = _CONTRACTS / "app-contract.rst"
_SITE = "https://als-apg.github.io/osprey/"


def _history_numbers(text: str) -> list[int]:
    """The first-column values of the page's history ``list-table``, header row excluded."""
    match = re.search(r"^History\n=+\n(.*?)(?=^\S[^\n]*\n[=\-~]+\n|\Z)", text, re.M | re.S)
    assert match, "the page has no History section"
    section = match.group(1)
    assert ".. list-table::" in section, "the History section holds no list-table"
    rows = re.findall(r"^   \* - (.*)$", section, re.M)
    assert rows and rows[0].strip() == "Number", f"unexpected header row: {rows[:1]}"
    return [int(row.strip()) for row in rows[1:]]


def test_history_has_one_row_per_number_up_to_the_current_one() -> None:
    """Raising ``APP_CONTRACT`` without recording what it broke fails here."""
    numbers = _history_numbers(_PAGE.read_text(encoding="utf-8"))
    assert numbers == list(range(1, APP_CONTRACT + 1)), (
        f"history rows {numbers}; expected 1..{APP_CONTRACT}. "
        "Add the row for the new number to app-contract.rst."
    )


def test_the_refusal_links_this_page() -> None:
    """The refusal message's address is the page that lists the changes."""
    path = APP_CONTRACT_URL.removeprefix(_SITE).removesuffix(".html")
    assert path == "reference/contracts/app-contract"
    assert (_PAGE.parent.parents[1] / f"{path}.rst") == _PAGE
    assert _PAGE.is_file()
