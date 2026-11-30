"""Unit tests for the optimizer-web sidecar's knob history route.

The archive is faked at the two seams the route reads through: the targets the
deployment's archive holds, and the reader of ten-minute means. Contracts: a
target with no archive and an archive that cannot be read draw nothing and say
why, a histogram counts every sample between the channel's minimum and maximum,
a channel is read once while its answer is fresh, and a request is bounded.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.optimizer_web import knob_history


@pytest.fixture
def archive(monkeypatch: pytest.MonkeyPatch):
    """An archive of the ``va`` target; ``reads`` lists what was asked of it."""
    knob_history.clear_cache()
    reads: list[tuple[list[str], timedelta]] = []
    held = {"A:SP": [0.0, 0.0, 0.0, 1.0], "FLAT": [2.5, 2.5]}

    async def read(channels: list[str], start: datetime, end: datetime) -> dict[str, list[float]]:
        reads.append((list(channels), end - start))
        return {c: held[c] for c in channels if c in held}

    monkeypatch.setattr(knob_history, "archived_targets", lambda: frozenset({"va"}))
    monkeypatch.setattr(knob_history, "read_means", read)
    app = FastAPI()
    app.include_router(knob_history.router)
    with TestClient(app) as client:
        yield client, reads
    knob_history.clear_cache()


def test_a_channel_answers_a_histogram_from_its_minimum_to_its_maximum(archive) -> None:
    client, reads = archive
    body = client.get("/knob-history", params={"target": "va", "channels": ["A:SP"]}).json()

    assert body["available"] is True
    assert body["days"] == 30
    found = body["channels"]["A:SP"]
    assert (found["min"], found["max"], found["samples"]) == (0.0, 1.0, 4)
    assert len(found["counts"]) == knob_history.VALUE_BINS
    assert (found["counts"][0], found["counts"][-1], sum(found["counts"])) == (3, 1, 4)
    assert reads == [(["A:SP"], timedelta(days=30))]


def test_a_channel_that_never_moved_is_one_bin_and_an_unknown_one_is_null(archive) -> None:
    client, _ = archive
    body = client.get(
        "/knob-history", params={"target": "va", "channels": ["FLAT", "NOT:ARCHIVED"]}
    ).json()

    assert body["channels"]["FLAT"] == {"min": 2.5, "max": 2.5, "counts": [2], "samples": 2}
    assert body["channels"]["NOT:ARCHIVED"] is None


def test_a_target_the_archive_does_not_hold_is_not_read(archive) -> None:
    client, reads = archive
    body = client.get("/knob-history", params={"target": "live", "channels": ["A:SP"]}).json()

    assert body["available"] is False
    assert "live" in body["reason"]
    assert reads == []


def test_an_archive_that_cannot_be_read_says_so_and_is_not_a_server_error(
    archive, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = archive

    async def refuse(*_args: object) -> dict[str, list[float]]:
        raise ConnectionError("connection refused")

    monkeypatch.setattr(knob_history, "read_means", refuse)
    response = client.get("/knob-history", params={"target": "va", "channels": ["A:SP"]})

    assert response.status_code == 200
    assert response.json()["available"] is False
    assert "connection refused" in response.json()["reason"]


def test_a_fresh_answer_is_served_without_a_second_read_and_each_period_is_its_own(archive) -> None:
    client, reads = archive
    params = {"target": "va", "channels": ["A:SP", "FLAT"]}
    first = client.get("/knob-history", params=params).json()
    again = client.get("/knob-history", params={**params, "channels": ["FLAT", "A:SP", "A:SP"]})
    client.get("/knob-history", params={**params, "days": 7})

    assert again.json()["channels"] == first["channels"]
    assert [span for _, span in reads] == [timedelta(days=30), timedelta(days=7)]


@pytest.mark.parametrize(
    "params",
    [
        {"target": "va"},
        {"channels": ["A:SP"]},
        {"target": "va", "channels": ["A:SP"], "days": 0},
        {"target": "va", "channels": ["A:SP"], "days": knob_history.MAX_DAYS + 1},
        {"target": "va", "channels": [f"C{i}" for i in range(knob_history.MAX_CHANNELS + 1)]},
    ],
)
def test_a_request_without_a_target_or_out_of_bounds_is_refused(archive, params: dict) -> None:
    client, reads = archive

    assert client.get("/knob-history", params=params).status_code == 422
    assert reads == []


def test_values_that_are_not_finite_are_not_counted() -> None:
    assert knob_history.histogram([float("nan"), float("inf")]) is None
    assert knob_history.histogram([1.0, float("nan"), 3.0])["samples"] == 2
