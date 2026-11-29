"""Tests for the run-export route's refusals that need no Tiled catalog.

`GET /runs/{id}/export` reads the catalog only; a deployment with no catalog
configured answers before any network read. These tests run with
`BLUESKY_TILED_URI` unset, so no container is involved. The catalog-backed
refusals are covered against a real server in
`tests/integration/test_tiled_export.py`. The CSV document the route writes
is pinned here too: each field's spelling, its quoting, and an integer column
kept integer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from osprey.services.bluesky_bridge import app as app_module
from osprey.services.bluesky_bridge import queue_backend as qb

_CSV_CELLS = Path(__file__).parents[2] / "fixtures" / "csv_cells.json"

_TILED_URI_ENV = "BLUESKY_TILED_URI"
_TILED_API_KEY_ENV = "BLUESKY_TILED_API_KEY"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(_TILED_URI_ENV, raising=False)
    monkeypatch.delenv(_TILED_API_KEY_ENV, raising=False)
    yield


@pytest.fixture
def from_uri_calls(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every `tiled.client.from_uri` call the request makes."""
    import tiled.client

    calls: list[Any] = []

    def _record(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        raise AssertionError("no Tiled client may be built when no catalog is configured")

    monkeypatch.setattr(tiled.client, "from_uri", _record)
    return calls


def test_an_export_with_no_catalog_is_a_settled_refusal(from_uri_calls: list[Any]) -> None:
    response = TestClient(app_module.app).get("/runs/some-run/export")

    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == qb.REASON_TILED_NOT_CONFIGURED
    assert detail["retryable"] is False
    assert "no tiled catalog is configured" in detail["detail"].lower()
    assert from_uri_calls == []


def test_an_unsupported_format_is_refused_before_the_catalog_check(
    from_uri_calls: list[Any],
) -> None:
    response = TestClient(app_module.app).get("/runs/some-run/export?format=bogus")

    assert response.status_code == 400, response.text
    assert response.json()["detail"]["code"] == qb.REASON_UNSUPPORTED_FORMAT
    assert response.json()["detail"]["retryable"] is False
    assert from_uri_calls == []


@pytest.mark.parametrize(("wire", "field"), json.loads(_CSV_CELLS.read_text()))
def test_the_bridge_spells_a_csv_field_as_the_panel_does(wire: Any, field: str) -> None:
    """The fixture the panel's CSV test reads too: one spelling for both files."""
    assert app_module._csv_field(wire) == field


def test_a_cell_that_is_not_text_is_written_as_its_refusal() -> None:
    """Bytes that are not UTF-8 reach the file as the refusal the data route serves."""
    import pandas as pd

    rows = app_module._json_rows(pd.DataFrame({"raw": [b"\xff\xfe"]}))

    assert app_module._csv_document(["raw"], rows) == "raw\r\nrefused: not text\r\n"


def test_an_integer_column_keeps_its_integers_next_to_a_float_column() -> None:
    """A run of only numeric columns spells each column by its own dtype.

    An integer keeps every digit, past 2**53 too, where the panel's export
    cannot; an integral float is spelled as the panel spells it, ``2``.
    """
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame(
        {
            "seq_num": np.array([1, 9007199254740993], dtype=np.int64),
            "x": np.array([0.5, 2.0]),
        }
    )

    document = app_module._csv_document(["seq_num", "x"], app_module._json_rows(frame))

    assert document == "seq_num,x\r\n1,0.5\r\n9007199254740993,2\r\n"


def test_the_csv_export_quotes_text_and_writes_an_array_as_one_field() -> None:
    """The node is read once; a comma or quote is quoted, an array is its whole list."""
    import numpy as np
    import pandas as pd

    class _Node:
        def read(self) -> Any:
            return pd.DataFrame(
                {
                    "seq_num": np.array([1], dtype=np.int64),
                    "note": pd.Series(['a, "b"'], dtype=object),
                    "spec": pd.Series([np.array([0.0, 1.5, np.nan])], dtype=object),
                }
            )

    assert app_module._csv_export(_Node()) == (
        'seq_num,note,spec\r\n1,"a, ""b""","[0,1.5,null]"\r\n'
    )
