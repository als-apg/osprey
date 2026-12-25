"""Unit tests for the optimizer-web sidecar's knob history route.

The archive is faked at the two seams the route reads through: the targets the
deployment's archive holds, and the reader of ten-minute means. Contracts: a
target with no archive and an archive that cannot be read draw nothing and say
why, a histogram counts every sample between the channel's minimum and maximum,
a channel is read once while its answer is fresh, and a request is bounded.

The reader is tested against a fake connector: each channel is its own query,
a few at a time, and the answer is the one a query of every channel gave.
Requests that ask for the same channel at once share one read. The start-up
warm-up reads the knobs of the current job and the newest stored run (the
service faked by ``httpx.MockTransport``), logs one line when the service or
the archive cannot be read, and is cancelled, with its read, when the app stops.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.optimizer_web import knob_history
from osprey.interfaces.optimizer_web.app import app
from osprey_connectors.archiver._timerange import long_frame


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
    assert "retry" not in body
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
    # A read that failed may pass the next time: the panel is told to ask again.
    assert response.json()["retry"] is True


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


@pytest.fixture(autouse=True)
def fresh():
    """An empty cache, with no read in flight, before and after every test."""
    knob_history.clear_cache()
    yield
    knob_history.clear_cache()


class _Connector:
    """An archive connector holding each channel's means; ``queries`` lists what it was asked."""

    def __init__(self, held: dict[str, list[float]]) -> None:
        self.held = held
        self.queries: list[list[str]] = []
        self.in_flight = 0
        self.peak = 0
        self.disconnected = 0

    async def get_data(
        self,
        channels: list[str],
        start: datetime,
        end: datetime,
        *,
        precision_ms: int,
        processing: str,
    ) -> pd.DataFrame:
        assert (precision_ms, processing) == (knob_history.BIN_MS, "mean")
        assert start < end
        self.queries.append(list(channels))
        if "BROKEN" in channels:
            raise ConnectionError("connection refused")
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.01)
        finally:
            self.in_flight -= 1
        return long_frame(
            {
                channel: pd.Series(
                    self.held[channel],
                    index=pd.date_range(start, periods=len(self.held[channel]), freq="10min"),
                    name=channel,
                )
                for channel in channels
                if channel in self.held
            }
        )

    async def disconnect(self) -> None:
        self.disconnected += 1


@pytest.fixture
def connector(monkeypatch: pytest.MonkeyPatch) -> _Connector:
    """The connector the factory builds for the deployment's archive."""
    from osprey_connectors.factory import ConnectorFactory

    held = {f"K{i}:SP": [float(i), float(i) + 0.5] for i in range(8)} | {"FLAT": [2.5, 2.5]}
    fake = _Connector(held)

    async def create(_config: dict) -> _Connector:
        return fake

    monkeypatch.setattr(ConnectorFactory, "create_archiver_connector", create)
    monkeypatch.setattr(knob_history, "_config", lambda: {"archiver": {"type": "fake"}})
    return fake


async def test_channels_are_read_a_few_at_a_time_and_answer_what_one_query_did(
    connector: _Connector,
) -> None:
    channels = [f"K{i}:SP" for i in range(8)] + ["FLAT", "NOT:ARCHIVED"]
    end = datetime.now(UTC)

    found = await knob_history.read_means(channels, end - timedelta(days=30), end)

    assert sorted(connector.queries) == sorted([channel] for channel in channels)
    assert connector.peak == knob_history.READS_AT_ONCE
    assert connector.disconnected == 1
    # What one query of every channel answered: each archived channel's means.
    assert found == connector.held


async def test_a_query_that_fails_stops_the_others_and_the_connector_is_closed(
    connector: _Connector,
) -> None:
    end = datetime.now(UTC)
    channels = ["BROKEN"] + [f"K{i}:SP" for i in range(8)]

    with pytest.raises(ConnectionError, match="connection refused"):
        await knob_history.read_means(channels, end - timedelta(days=30), end)

    assert len(connector.queries) < len(channels)
    assert (connector.in_flight, connector.disconnected) == (0, 1)


def _held_reader(reads: list[list[str]], release: asyncio.Event) -> knob_history.Reader:
    """A reader that records each read and answers once ``release`` is set."""

    async def read(channels: list[str], start: datetime, end: datetime) -> dict[str, list[float]]:
        assert start < end
        reads.append(list(channels))
        await release.wait()
        return {channel: [1.0, 2.0] for channel in channels}

    return read


async def test_requests_at_once_for_the_same_channel_share_one_read() -> None:
    reads: list[list[str]] = []
    release = asyncio.Event()
    read = _held_reader(reads, release)
    asked = [["A", "B"], ["B", "A"], ["B", "C"]]
    requests = [
        asyncio.create_task(knob_history.histograms("va", channels, 30, reader=read))
        for channels in asked
    ]
    await asyncio.sleep(0)
    release.set()
    first, second, third = await asyncio.gather(*requests)

    assert reads == [["A", "B"], ["C"]]
    assert second == first
    assert third == {"B": first["B"], "C": first["A"]}


async def test_a_request_that_goes_away_leaves_its_read_to_the_one_still_waiting() -> None:
    reads: list[list[str]] = []
    release = asyncio.Event()
    read = _held_reader(reads, release)
    gone = asyncio.create_task(knob_history.histograms("va", ["A"], 30, reader=read))
    waiting = asyncio.create_task(knob_history.histograms("va", ["A"], 30, reader=read))
    await asyncio.sleep(0)
    gone.cancel()
    release.set()

    assert (await waiting)["A"]["samples"] == 2
    assert gone.cancelled()
    assert reads == [["A"]]


_SERVICE = "http://optimizer.test"

#: The environment both runs tune: six knobs, each with its setpoint channel.
_RING = {
    "id": "ring",
    "revision": "r1",
    "variables": {f"k{i}": {"setpoint_pv": f"K{i}:SP"} for i in range(6)},
}

#: What a draft made from it records.
_MADE_FROM_RING = {
    "environment_name": "ring",
    "environment_id": "ring",
    "environment_revision": "r1",
}


def _service(answers: dict[str, object]) -> httpx.AsyncClient:
    """A client onto an optimizer service answering ``answers`` by path, 404 otherwise."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path in answers:
            return httpx.Response(200, json=answers[request.url.path])
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.AsyncClient(transport=httpx.MockTransport(answer))


def _runs(current: dict, newest: dict) -> dict[str, object]:
    """The service's answers for a current job and a newest stored run on ``ring``."""
    stamp = "2026-11-30_10-00-00"
    return {
        "/jobs/current": {"job_id": "job-1"},
        "/jobs/job-1/config": {**_MADE_FROM_RING, **current},
        "/results": [
            {"run_id": f"ring/{stamp}", "environment": "ring", "timestamp": stamp},
            {"run_id": "ring/older", "environment": "ring", "timestamp": "older"},
        ],
        f"/results/ring/{stamp}": {
            "config": {**_MADE_FROM_RING, **newest},
            "channels": {f"k{i}": f"K{i}:SP" for i in range(6)},
        },
        "/environments/ring": _RING,
    }


def _lines(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == knob_history.__name__]


@pytest.fixture
def warm_archive(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    """An archive of the ``va`` target; ``reads`` lists what the warm-up asked of it."""
    reads: list[list[str]] = []

    async def read(channels: list[str], start: datetime, end: datetime) -> dict[str, list[float]]:
        assert end - start == timedelta(days=knob_history.DEFAULT_DAYS)
        reads.append(list(channels))
        return {channel: [0.0, 1.0] for channel in channels}

    monkeypatch.setattr(knob_history, "archived_targets", lambda: frozenset({"va"}))
    monkeypatch.setattr(knob_history, "read_means", read)
    caplog.set_level(logging.INFO, logger=knob_history.__name__)
    return reads


async def test_the_warm_up_reads_the_knobs_of_the_current_job_and_the_newest_run(
    warm_archive: list[list[str]], caplog: pytest.LogCaptureFixture
) -> None:
    answers = _runs(
        {"control_target": "va", "variables": ["k0", "k1", "k2", "k3", "k4"]},
        {"control_target": "va", "variables": ["k4", "k5"]},
    )
    async with _service(answers) as client:
        await knob_history.warm(client, _SERVICE)

    assert warm_archive == [["K0:SP", "K1:SP", "K2:SP", "K3:SP"], ["K4:SP", "K5:SP"]]

    async def refuse(*_args: object) -> dict[str, list[float]]:
        raise AssertionError("a warmed channel is read again")

    channels = [f"K{i}:SP" for i in range(6)]
    found = await knob_history.histograms("va", channels, knob_history.DEFAULT_DAYS, reader=refuse)
    assert all(found[channel]["samples"] == 2 for channel in channels)
    assert [record.getMessage() for record in _lines(caplog)][0].startswith(
        "Knob history warmed: 6 channels"
    )


async def test_the_warm_up_reads_only_archived_targets_and_only_so_many_channels(
    warm_archive: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(knob_history, "WARM_CHANNELS", 2)
    # The current job names no variables, so it tunes all six; the newest run
    # drove the machine, whose history this archive does not hold.
    answers = _runs({"control_target": "va"}, {"control_target": "live", "variables": ["k5"]})
    async with _service(answers) as client:
        await knob_history.warm(client, _SERVICE)

    assert warm_archive == [["K0:SP", "K1:SP"]]


async def test_a_stored_run_is_warmed_by_the_channels_it_wrote(
    warm_archive: list[list[str]],
) -> None:
    """Its environment's name has another knob mapping by now; the current job drafts from that."""
    answers = _runs(
        {"control_target": "va", "variables": ["k0"], "environment_revision": "r2"},
        {"control_target": "va", "variables": ["k0"]},
    )
    answers["/environments/ring"] = {
        "id": "ring",
        "revision": "r2",
        "variables": {"k0": {"setpoint_pv": "NEW:SP"}},
    }
    async with _service(answers) as client:
        await knob_history.warm(client, _SERVICE)

    assert warm_archive == [["NEW:SP", "K0:SP"]]


@pytest.mark.parametrize(
    "served",
    [
        pytest.param({"id": "5f" * 16}, id="another environment has the name"),
        pytest.param({"revision": "r2"}, id="changed"),
    ],
)
async def test_nothing_is_warmed_for_a_run_whose_channels_are_not_known(
    warm_archive: list[list[str]], served: dict[str, str]
) -> None:
    """The draft's environment is served no more, and the stored run recorded no channels."""
    answers = _runs({"control_target": "va"}, {"control_target": "va"})
    answers["/environments/ring"] = {**_RING, **served}
    for path, answer in answers.items():
        if path.startswith("/results/") and isinstance(answer, dict):
            answer["channels"] = None
    async with _service(answers) as client:
        await knob_history.warm(client, _SERVICE)

    assert warm_archive == []


async def test_a_plugin_is_warmed_by_its_id_alone(warm_archive: list[list[str]]) -> None:
    """A plugin's details state no revision."""
    answers = _runs({"control_target": "va", "variables": ["k0"]}, {"control_target": "live"})
    answers["/environments/ring"] = {**_RING, "revision": None}
    async with _service(answers) as client:
        await knob_history.warm(client, _SERVICE)

    assert warm_archive == [["K0:SP"]]


async def test_a_service_that_cannot_be_read_ends_the_warm_up_with_one_line(
    warm_archive: list[list[str]], caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
        await knob_history.warm(client, _SERVICE)

    assert warm_archive == []
    (line,) = _lines(caplog)
    assert line.levelno == logging.INFO
    assert "optimizer service could not be read: connection refused" in line.getMessage()
    assert line.exc_info is None


def _eventually(check: Callable[[], object], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_an_archive_that_fails_at_start_up_is_logged_once_and_the_app_serves(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    attempts: list[list[str]] = []

    async def knobs(*_args: object) -> dict[str, list[str]]:
        return {"va": [f"K{i}:SP" for i in range(8)]}

    async def refuse(channels: list[str], *_args: object) -> dict[str, list[float]]:
        attempts.append(list(channels))
        raise ConnectionError("connection refused")

    monkeypatch.setattr(knob_history, "archived_targets", lambda: frozenset({"va"}))
    monkeypatch.setattr(knob_history, "_knob_channels", knobs)
    monkeypatch.setattr(knob_history, "read_means", refuse)
    caplog.set_level(logging.INFO, logger=knob_history.__name__)

    with TestClient(app) as client:
        _eventually(lambda: _lines(caplog))
        assert client.get("/health").status_code == 200

    assert attempts == [["K0:SP", "K1:SP", "K2:SP", "K3:SP"]]
    (line,) = _lines(caplog)
    assert line.levelno == logging.WARNING
    assert "archive could not be read: connection refused" in line.getMessage()
    assert line.exc_info is None


def test_the_app_stopping_cancels_the_warm_up_and_its_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    ended: list[str] = []

    async def knobs(*_args: object) -> dict[str, list[str]]:
        return {"va": ["K0:SP"]}

    async def hang(*_args: object) -> dict[str, list[float]]:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ended.append("cancelled")
            raise
        return {}

    monkeypatch.setattr(knob_history, "archived_targets", lambda: frozenset({"va"}))
    monkeypatch.setattr(knob_history, "_knob_channels", knobs)
    monkeypatch.setattr(knob_history, "read_means", hang)

    with TestClient(app):
        assert started.wait(5)

    assert ended == ["cancelled"]
    assert knob_history._reads == {}


def test_a_deployment_that_keeps_no_history_is_never_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """``archiver.type: no_archiver`` serves no target: the panel is told the
    history is not available, with nothing to retry, and no connector is built."""
    knob_history.clear_cache()
    config = {
        "control_system": {"type": "virtual_accelerator"},
        "services": {"virtual_accelerator": {"port": 5064}},
        "archiver": {"type": "no_archiver"},
    }
    reads: list[object] = []

    async def read(*args: object) -> dict[str, list[float]]:
        reads.append(args)
        return {}

    monkeypatch.setattr(knob_history, "_config", lambda: config)
    monkeypatch.setattr(knob_history, "read_means", read)
    app = FastAPI()
    app.include_router(knob_history.router)

    assert knob_history.archived_targets() == frozenset()
    with TestClient(app) as client:
        for target in ("va", "standin", "live"):
            body = client.get("/knob-history", params={"target": target, "channels": ["A:SP"]})
            assert body.json()["available"] is False
            assert "retry" not in body.json()
    assert reads == []
