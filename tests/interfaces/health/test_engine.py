"""Tests for `HealthCheckEngine`, the `/checks` cache + refresh scheduler (task 2.3).

Behaviors under test, per the proposal's route-test criteria:

- **Cold / warming:** the first `/checks` returns a ``warming`` envelope and kicks
  exactly one background run; concurrent cold callers share it.
- **Steady state + refresh-ahead:** the cache is served in constant time; a
  request past ``interval_s − suite_timeout_s`` kicks a refresh (fake clock);
  ``stale`` flips only past ``interval_s``.
- **Envelope + unfiltered serving:** ``CheckReport.to_dict()`` plus
  ``stale/warming/interval_s/title``; the suite always runs ``full=False``,
  ``categories=None``; plugin-diagnostic and restart-notice rows are appended.
- **Start-up run:** ``warm`` starts the first run with no request, shares the
  single flight, never leaves the first requested refresh suppressed, and keeps
  no report from a run whose probes were cut short.
- **Circuit breaker:** a wedged sync phase (real ``offload`` timeout leaving a
  live daemon thread) trips suppression; a completing phase does not; suppression
  resumes on a disk-signature change or after the backoff.

Timing is driven by an injected fake clock and the breaker's disk probe by an
injected signature, so no test sleeps or touches the wall clock.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import pytest

from osprey.health import offload
from osprey.health.config import HealthSettings
from osprey.health.lifecycle import RESTART_NOTICE_MESSAGE, HealthRuntimeLifecycle
from osprey.health.loader import LoadedHealthConfig
from osprey.health.models import CheckReport, CheckResult, Status
from osprey.interfaces.health.engine import HealthCheckEngine


def _settings(
    *, suite_timeout_s: float = 30.0, interval_s: float = 60.0, title: str = "T"
) -> HealthSettings:
    return HealthSettings(
        suite_timeout_s=suite_timeout_s,
        interval_s=interval_s,
        on_demand_timeout_s=None,
        title=title,
    )


def _loaded(
    settings: HealthSettings,
    *,
    expanded: dict[str, Any] | None = None,
    extra_rows: list[Any] | None = None,
    config_ok: bool = True,
) -> LoadedHealthConfig:
    exp = {} if expanded is None else expanded
    return LoadedHealthConfig(
        records=[],  # empty suite → run_health_suite returns an empty report fast
        extra_rows=extra_rows or [],
        settings=settings,
        expanded=exp,
        control_system=(exp or {}).get("control_system", {}) or {},
        config_ok=config_ok,
    )


class _FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class _FakeLoader:
    """Loader returning a fixed (or swappable) `LoadedHealthConfig`, counting calls."""

    def __init__(self, result: LoadedHealthConfig) -> None:
        self.result = result
        self.calls = 0

    def load(self) -> LoadedHealthConfig:
        self.calls += 1
        return self.result


class _HangingLoader:
    """Loader whose `load` blocks until released — trips the breaker via a live thread."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.calls = 0

    def load(self) -> LoadedHealthConfig:
        self.calls += 1
        self.release.wait(timeout=10)
        return _loaded(_settings())


def _engine(loader: Any, **kwargs: Any) -> tuple[HealthCheckEngine, HealthRuntimeLifecycle]:
    lifecycle = HealthRuntimeLifecycle()
    engine = HealthCheckEngine(loader=loader, lifecycle=lifecycle, **kwargs)
    return engine, lifecycle


async def _drain(engine: HealthCheckEngine) -> None:
    """Await the in-flight refresh, if any, so its cache write lands."""
    task = engine.current_refresh_task()
    if task is not None:
        await task


# -- cold / warming ------------------------------------------------------------


async def test_cold_checks_returns_warming_and_kicks_one_run() -> None:
    loader = _FakeLoader(_loaded(_settings(interval_s=90.0, title="Zero-Config")))
    engine, _ = _engine(loader, settings=_settings(interval_s=90.0, title="Zero-Config"))

    env = engine.get_checks()
    assert env["warming"] is True
    assert env["stale"] is True
    assert env["results"] == []
    assert env["interval_s"] == 90.0
    assert env["title"] == "Zero-Config"
    assert engine.current_refresh_task() is not None  # first run kicked

    await _drain(engine)
    assert loader.calls == 1

    env2 = engine.get_checks()
    assert env2["warming"] is False


async def test_concurrent_cold_callers_share_one_run() -> None:
    loader = _FakeLoader(_loaded(_settings()))
    engine, _ = _engine(loader)

    first = engine.get_checks()
    second = engine.get_checks()  # while the first run is still in flight
    assert first["warming"] is True
    assert second["warming"] is True

    await _drain(engine)
    assert loader.calls == 1  # exactly one suite run, not one per caller


# -- start-up run --------------------------------------------------------------


async def test_warm_runs_the_first_refresh_before_any_request() -> None:
    loader = _FakeLoader(_loaded(_settings()))
    engine, _ = _engine(loader, settings=_settings())

    task = engine.warm()

    assert task is not None
    assert engine.current_refresh_task() is task
    await _drain(engine)
    assert loader.calls == 1
    # The first request finds the report and starts nothing.
    env = engine.get_checks()
    assert env["warming"] is False
    assert engine.current_refresh_task() is None
    assert loader.calls == 1
    # A report is held: a second call starts nothing.
    assert engine.warm() is None


async def test_a_request_during_the_start_up_run_shares_it() -> None:
    loader = _FakeLoader(_loaded(_settings()))
    engine, _ = _engine(loader, settings=_settings())

    task = engine.warm()
    assert engine.warm() is None
    env = engine.get_checks()

    assert env["warming"] is True
    assert engine.current_refresh_task() is task
    await _drain(engine)
    assert loader.calls == 1


async def test_a_start_up_run_that_leaves_threads_behind_does_not_suppress_the_first_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _FakeClock()
    loader = _HangingLoader()
    settings = _settings(suite_timeout_s=0.05, interval_s=0.1)
    engine, _ = _engine(loader, settings=settings, clock=clock, backoff_factor=1000.0)

    try:
        with caplog.at_level(logging.INFO, logger="osprey.interfaces.health.engine"):
            engine.warm()
            await _drain(engine)  # times out, thread abandoned and alive: the cycle trips

        assert loader.calls == 1
        assert any("suppressing refreshes" in r.message for r in caplog.records)
        assert any("first requested refresh is not suppressed" in r.message for r in caplog.records)

        # The first request gets a refresh of its own.
        assert engine.get_checks()["warming"] is True
        assert engine.current_refresh_task() is not None
        await _drain(engine)
        assert loader.calls == 2

        # That one's trip holds: the breaker is as it is after any wedged cycle.
        engine.get_checks()
        assert engine.current_refresh_task() is None
        assert loader.calls == 2
        assert engine.warm() is None
    finally:
        loader.release.set()


async def test_a_start_up_report_whose_probes_were_cut_short_is_not_served(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A probe that timed out while the process was starting says nothing of the system."""
    release = threading.Event()
    suites = 0

    async def suite(_records: Any, **_kwargs: Any) -> CheckReport:
        nonlocal suites
        suites += 1
        if suites == 1:
            # The start-up run: one probe does not answer in its time.
            with pytest.raises(TimeoutError):
                await offload.run_sync(release.wait, timeout_s=0.01)
            release.set()
            return CheckReport(results=[CheckResult("probe", "c", Status.ERROR, "timed out")])
        return CheckReport(results=[CheckResult("probe", "c", Status.OK, "fine")])

    monkeypatch.setattr("osprey.health.refresh.run_health_suite", suite)
    loader = _FakeLoader(_loaded(_settings()))
    engine, _ = _engine(loader, settings=_settings())

    with caplog.at_level(logging.INFO, logger="osprey.interfaces.health.engine"):
        engine.warm()
        await _drain(engine)

    assert any("its report is not kept" in r.message for r in caplog.records)
    # The first request is told the report is on its way, and starts a run.
    env = engine.get_checks()
    assert env["warming"] is True
    assert env["results"] == []
    await _drain(engine)
    env = engine.get_checks()
    assert env["warming"] is False
    assert [row["message"] for row in env["results"]] == ["fine"]
    assert suites == 2


async def test_a_start_up_report_that_only_reached_the_suite_deadline_is_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dead backends reach the deadline every run; a second run would only double the wait."""

    async def suite(_records: Any, **_kwargs: Any) -> CheckReport:
        return CheckReport(deadline_hit=True)

    monkeypatch.setattr("osprey.health.refresh.run_health_suite", suite)
    loader = _FakeLoader(_loaded(_settings()))
    engine, _ = _engine(loader, settings=_settings())

    engine.warm()
    await _drain(engine)

    env = engine.get_checks()
    assert env["warming"] is False
    assert env["deadline_hit"] is True
    assert loader.calls == 1


# -- envelope + unfiltered serving ---------------------------------------------


async def test_envelope_shape_and_appended_rows() -> None:
    extra = CheckResult("plugin.load", "plugins", Status.ERROR, "boom")
    loader = _FakeLoader(_loaded(_settings(title="System Health"), extra_rows=[extra]))
    engine, _ = _engine(loader, settings=_settings(title="System Health"))

    engine.get_checks()
    await _drain(engine)
    env = engine.get_checks()

    # Wire contract: report keys + envelope keys.
    for key in (
        "summary",
        "ok",
        "errors",
        "skips",
        "total",
        "elapsed_ms",
        "deadline_hit",
        "results",
    ):
        assert key in env
    assert env["stale"] is False
    assert env["warming"] is False
    assert env["interval_s"] == 60.0
    assert env["title"] == "System Health"
    # Plugin-diagnostic row is appended, unfiltered.
    assert any(r["name"] == "plugin.load" for r in env["results"])


async def test_suite_run_is_unfiltered_and_never_on_demand(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    # ``run_health_suite``'s signature, and a variadic tail: the body asserts on what arrived
    # in ``kwargs``, so the leading parameter only has to be accepted.
    async def fake_suite(records: Any, **kwargs: Any) -> Any:  # noqa: ARG001
        captured.update(kwargs)
        from osprey.health.models import CheckReport

        return CheckReport()

    monkeypatch.setattr("osprey.health.refresh.run_health_suite", fake_suite)

    loader = _FakeLoader(_loaded(_settings(), expanded={"api": {"providers": {}}}))
    engine, _ = _engine(loader)
    engine.get_checks()
    await _drain(engine)

    assert captured["full"] is False
    assert captured["categories"] is None
    assert captured["config"] == {"api": {"providers": {}}}  # config conduit forwarded


async def test_restart_notice_row_is_appended() -> None:
    notice = CheckResult("control_system", "configuration", Status.WARNING, RESTART_NOTICE_MESSAGE)

    class _NoticeLifecycle(HealthRuntimeLifecycle):
        def reconcile(self, expanded: dict[str, Any] | None) -> list[CheckResult]:
            super().reconcile(expanded)  # preserve the runtime-construction contract
            return [notice]

    lifecycle = _NoticeLifecycle()
    loader = _FakeLoader(_loaded(_settings()))
    engine = HealthCheckEngine(loader=loader, lifecycle=lifecycle)

    engine.get_checks()
    await _drain(engine)
    env = engine.get_checks()

    assert any(r["message"] == RESTART_NOTICE_MESSAGE for r in env["results"])


# -- refresh-ahead + staleness (fake clock) ------------------------------------


async def test_refresh_ahead_and_stale_thresholds() -> None:
    clock = _FakeClock()
    settings = _settings(suite_timeout_s=30.0, interval_s=60.0)
    loader = _FakeLoader(_loaded(settings))
    engine, _ = _engine(loader, settings=settings, clock=clock)

    # First (cold) run, cached at t.
    engine.get_checks()
    await _drain(engine)
    assert loader.calls == 1

    # Age below the refresh-ahead threshold (interval − suite_timeout = 30): no kick.
    clock.advance(25.0)
    env = engine.get_checks()
    await _drain(engine)
    assert loader.calls == 1
    assert env["stale"] is False

    # Age past the refresh-ahead threshold but under interval: kick, not yet stale.
    clock.advance(10.0)  # age now 35
    env = engine.get_checks()
    assert env["stale"] is False
    await _drain(engine)
    assert loader.calls == 2

    # Fresh cache again (re-cached at t=1035). Push age past interval → stale.
    clock.advance(65.0)
    env = engine.get_checks()
    assert env["stale"] is True
    await _drain(engine)


async def test_get_checks_is_single_flight_under_repeated_calls() -> None:
    clock = _FakeClock()
    settings = _settings(suite_timeout_s=30.0, interval_s=60.0)
    loader = _FakeLoader(_loaded(settings))
    engine, _ = _engine(loader, settings=settings, clock=clock)

    engine.get_checks()
    await _drain(engine)

    # Past the refresh-ahead threshold; three rapid polls must not stack runs.
    clock.advance(40.0)
    engine.get_checks()
    engine.get_checks()
    engine.get_checks()
    await _drain(engine)
    assert loader.calls == 2  # one cold + one refresh-ahead, never three


# -- circuit breaker -----------------------------------------------------------


async def test_breaker_trips_on_wedged_sync_phase_and_suppresses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _FakeClock()
    loader = _HangingLoader()
    # Tiny suite_timeout so offload.run_sync abandons the hung load quickly.
    settings = _settings(suite_timeout_s=0.05, interval_s=0.1)
    engine, _ = _engine(loader, settings=settings, clock=clock)

    try:
        with caplog.at_level(logging.WARNING, logger="osprey.interfaces.health.engine"):
            engine.get_checks()  # kicks the wedged refresh
            await _drain(engine)  # times out → thread abandoned, still alive → trip

        assert loader.calls == 1
        # Suppressed: a subsequent poll must not kick a second run.
        env = engine.get_checks()
        assert env["warming"] is True  # still no report
        await _drain(engine)
        assert loader.calls == 1
        assert any("suppressing refreshes" in r.message for r in caplog.records)
    finally:
        loader.release.set()  # let the daemon thread finish so it prunes


async def test_breaker_does_not_trip_on_completing_phase() -> None:
    clock = _FakeClock()
    loader = _FakeLoader(_loaded(_settings(suite_timeout_s=30.0, interval_s=60.0)))
    engine, _ = _engine(
        loader, settings=_settings(suite_timeout_s=30.0, interval_s=60.0), clock=clock
    )

    engine.get_checks()
    await _drain(engine)
    # A completing sync phase abandons nothing; a later refresh-ahead kick fires.
    clock.advance(40.0)
    engine.get_checks()
    await _drain(engine)
    assert loader.calls == 2


async def test_breaker_resumes_on_disk_signature_change() -> None:
    clock = _FakeClock()
    loader = _HangingLoader()
    sig = {"v": 0}
    settings = _settings(suite_timeout_s=0.05, interval_s=0.1)
    engine, _ = _engine(
        loader,
        settings=settings,
        clock=clock,
        disk_signature=lambda: sig["v"],
        backoff_factor=1000.0,  # backoff far away → only a disk change can resume
    )

    try:
        engine.get_checks()
        await _drain(engine)
        assert loader.calls == 1

        # Still suppressed (backoff not elapsed, sig unchanged).
        engine.get_checks()
        await _drain(engine)
        assert loader.calls == 1

        # A config/.env edit changes the signature → next poll resumes.
        sig["v"] = 1
        engine.get_checks()
        await _drain(engine)
        assert loader.calls == 2
    finally:
        loader.release.set()


async def test_breaker_resumes_after_backoff_elapses() -> None:
    clock = _FakeClock()
    loader = _HangingLoader()
    settings = _settings(suite_timeout_s=0.05, interval_s=0.1)
    engine, _ = _engine(
        loader,
        settings=settings,
        clock=clock,
        disk_signature=lambda: 0,  # constant → only the backoff can resume
        backoff_factor=10.0,
    )

    try:
        engine.get_checks()
        await _drain(engine)
        assert loader.calls == 1

        # Within the backoff window: still suppressed.
        clock.advance(0.5)
        engine.get_checks()
        await _drain(engine)
        assert loader.calls == 1

        # Past ~backoff_factor × interval_s (10 × 0.1 = 1.0s): resume.
        clock.advance(5.0)
        engine.get_checks()
        await _drain(engine)
        assert loader.calls == 2
    finally:
        loader.release.set()


# -- teardown wiring -----------------------------------------------------------


async def test_engine_wires_inflight_task_provider_to_lifecycle() -> None:
    loader = _FakeLoader(_loaded(_settings()))
    engine, lifecycle = _engine(loader)

    # Idle: no in-flight task exposed.
    assert lifecycle._inflight_task_provider is not None
    assert lifecycle._inflight_task_provider() is None

    engine.get_checks()  # kick a refresh
    # The lifecycle now sees the engine's in-flight refresh task for teardown.
    assert lifecycle._inflight_task_provider() is engine.current_refresh_task()
    await _drain(engine)


# -- re-probe -----------------------------------------------------------------


def _counting_records(counts: dict[str, int]) -> list[Any]:
    from osprey.health.config import CategoryRecord, Cost

    def make(name: str) -> Any:
        def run() -> list[CheckResult]:
            counts[name] = counts.get(name, 0) + 1
            return [CheckResult(f"{name}.row", name, Status.OK, f"run {counts[name]}")]

        return run

    return [CategoryRecord(name=n, cost=Cost.POLL, timeout_s=5.0, func=make(n)) for n in "ab"]


async def test_reprobe_reruns_one_category_and_merges_it_into_the_cache() -> None:
    counts: dict[str, int] = {}
    loaded = _loaded(_settings())._replace(records=_counting_records(counts))
    wall = iter([100.0, 200.0, 300.0])
    engine, _ = _engine(_FakeLoader(loaded), wall_clock=lambda: next(wall))
    engine.get_checks()
    await _drain(engine)

    env = await engine.reprobe(checks=["b.row"])

    assert counts == {"a": 1, "b": 2}
    rows = {r["name"]: r for r in env["results"]}
    assert rows["a.row"]["message"] == "run 1"
    assert rows["b.row"]["message"] == "run 2"
    assert rows["a.row"]["probed_at"] == 100.0
    assert rows["b.row"]["probed_at"] == 200.0
    assert env["scanned_at"] == 100.0


async def test_reprobe_during_a_refresh_waits_for_it_instead_of_running_twice() -> None:
    counts: dict[str, int] = {}
    loaded = _loaded(_settings())._replace(records=_counting_records(counts))
    engine, _ = _engine(_FakeLoader(loaded))
    engine.get_checks()  # kicks the first refresh

    await engine.reprobe(checks=["a.row"])

    assert counts == {"a": 1, "b": 1}


async def test_rescan_runs_everything() -> None:
    counts: dict[str, int] = {}
    loaded = _loaded(_settings())._replace(records=_counting_records(counts))
    engine, _ = _engine(_FakeLoader(loaded))
    engine.get_checks()
    await _drain(engine)

    await engine.reprobe()

    assert counts == {"a": 2, "b": 2}


async def test_reprobe_of_an_on_demand_row_runs_it_and_the_poll_never_does() -> None:
    from osprey.health.config import CategoryRecord, Cost

    ran: list[str] = []

    def costly() -> list[CheckResult]:
        ran.append("costly")
        return [CheckResult("costly.row", "costly", Status.OK, "answered")]

    record = CategoryRecord(name="costly", cost=Cost.ON_DEMAND, timeout_s=5.0, func=costly)
    loaded = _loaded(_settings())._replace(records=[record])
    engine, _ = _engine(_FakeLoader(loaded))
    engine.get_checks()
    await _drain(engine)
    await engine.reprobe()  # a rescan is a poll: never the costly tier
    assert ran == []

    env = await engine.reprobe(checks=["costly"])

    assert ran == ["costly"]
    assert [r["name"] for r in env["results"]] == ["costly.row"]


async def test_a_partial_reprobe_keeps_a_shared_row_and_all_its_consumers() -> None:
    from osprey.health.config import CategoryRecord, Cost

    def make(name: str, row: str, status: Status, message: str) -> CategoryRecord:
        return CategoryRecord(
            name=name,
            cost=Cost.POLL,
            timeout_s=5.0,
            func=lambda: [CheckResult(row, name, status, message)],
        )

    records = [
        make("graphdb", "graphdb_connection", Status.OK, "reachable (bolt://h:1)"),
        make("reach", "reach.graphdb", Status.WARNING, "graph MCP server: unreachable"),
        make("channel_finder", "channel_finder_store", Status.OK, "reachable"),
    ]
    loaded = _loaded(_settings())._replace(records=records)
    engine, _ = _engine(_FakeLoader(loaded))
    engine.get_checks()
    await _drain(engine)

    env = await engine.reprobe(checks=["graphdb_connection"])

    (row,) = env["results"]
    assert (row["name"], row["category"], row["status"]) == (
        "graphdb_connection",
        "graphdb",
        "warning",
    )
    assert set(row["used_by"]) == {"graph store service", "graph MCP server", "channel finder"}


async def test_a_partial_reprobe_does_not_add_a_second_baseline_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from osprey.health.runtime import BASELINE_ROW_CATEGORY, BASELINE_ROW_NAME, HealthRuntime

    banner = CheckResult(BASELINE_ROW_NAME, BASELINE_ROW_CATEGORY, Status.SKIP, "switched")
    monkeypatch.setattr(HealthRuntime, "baseline_pinned_row", lambda _self: banner)
    counts: dict[str, int] = {}
    loaded = _loaded(_settings())._replace(records=_counting_records(counts))
    engine, _ = _engine(_FakeLoader(loaded))
    engine.get_checks()
    await _drain(engine)

    await engine.reprobe(checks=["a.row"])
    env = await engine.reprobe(checks=["b.row"])

    names = [r["name"] for r in env["results"]]
    assert names.count(BASELINE_ROW_NAME) == 1
