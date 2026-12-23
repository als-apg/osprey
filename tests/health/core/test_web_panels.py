"""Tests for the core ``web_panels`` health category.

Drives the category's concurrent panel probes through an injected
:class:`httpx.MockTransport`, exercising target resolution (built-in panels via
the web-server registry, custom panels via their configured url), the
health-endpoint vs reachability-stand-in distinction, port overrides from
config, and the status mapping for reachable / degraded / unreachable panels.
"""

from __future__ import annotations

import httpx
import pytest

from osprey.health.core import web_panels as web_panels_module
from osprey.health.core.web_panels import CATEGORY, web_panels
from osprey.health.models import CheckResult, Status
from osprey.interfaces._loop_delay import StallSummary
from osprey.interfaces.web_terminal.sidecar_status import (
    SidecarStatus,
    status_path,
    write_status,
)
from osprey.port_layout import default_port

#: The URL a facility writes for a custom "plan" panel — the bluesky sidecar's
#: own slot, so the sample is an address this deployment actually publishes.
_PLAN_URL = f"http://localhost:{default_port('bluesky_web')}"

#: A base OTHER than this deployment's, so an env override that must beat the
#: config cannot pass by coinciding with the layout value the config carries.
_OTHER_BASE = 20000
_MOVED_ARIEL_PORT = default_port("ariel", base=_OTHER_BASE)
_MOVED_OKF_PORT = default_port("okf", base=_OTHER_BASE)


async def _run(config, *, handler=None, shared_root=None) -> dict[str, CheckResult]:
    """Run the category against a mock transport, keyed by row name."""
    transport = httpx.MockTransport(handler or (lambda r: httpx.Response(200, text="ok")))
    results = await web_panels(config, transport=transport, shared_root=shared_root)()
    assert isinstance(results, list)
    assert all(r.category == CATEGORY for r in results)
    return {r.name: r for r in results}


def _cfg(panels: dict, **extra) -> dict:
    cfg: dict = {"web": {"panels": panels}}
    cfg.update(extra)
    return cfg


class TestTargetResolution:
    async def test_no_web_block_contributes_no_rows(self):
        """No `web:` block ⇒ no web terminal in this build ⇒ nothing to report."""
        assert await _run({}) == {}

    @pytest.mark.parametrize("web", [{}, {"panels": {}}])
    async def test_artifacts_is_probed_whenever_the_terminal_is_configured(self, web):
        """`artifacts` is a UNIVERSAL panel — on whether or not it is listed.

        Mirrors ``web_terminal.app._load_panel_config``, which seeds `enabled`
        with ``UNIVERSAL_PANELS`` before reading ``web.panels`` at all, so a
        bare ``web:`` block still runs the workspace panel.
        """
        rows = await _run({"web": web})
        assert set(rows) == {"web_panels.artifacts"}

    async def test_builtin_panels_probe_their_registry_health_url(self):
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        await _run(_cfg({"ariel": {"enabled": True}, "okf": True}), handler=handler)

        # Each panel's layout slot at the default base — no config moves them.
        assert f"http://127.0.0.1:{default_port('ariel')}/health" in seen
        assert f"http://127.0.0.1:{default_port('okf')}/health" in seen
        assert f"http://127.0.0.1:{default_port('artifact')}/health" in seen  # universal

    async def test_disabled_builtin_is_not_probed(self):
        rows = await _run(_cfg({"ariel": {"enabled": False}}))
        assert "web_panels.ariel" not in rows

    async def test_config_port_override_is_honoured(self):
        """A facility that moves a panel's port is probed where it actually runs."""
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        cfg = _cfg({"ariel": True}, ariel={"web": {"port": 9999, "host": "10.0.0.5"}})
        await _run(cfg, handler=handler)

        assert "http://10.0.0.5:9999/health" in seen

    async def test_custom_panel_uses_its_health_endpoint(self):
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        await _run(
            _cfg(
                {
                    "events": {
                        "label": "EVENTS",
                        "url": "http://localhost:8020",
                        "path": "/dashboard",
                        "health_endpoint": "/health",
                    }
                }
            ),
            handler=handler,
        )
        assert "http://localhost:8020/health" in seen

    async def test_custom_panel_without_health_endpoint_falls_back_to_its_path(self):
        """A URL panel with no health endpoint is probed at its entry path instead."""
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        rows = await _run(
            _cfg({"plan": {"label": "PLAN", "url": _PLAN_URL, "path": "/plan/"}}),
            handler=handler,
        )
        assert f"{_PLAN_URL}/plan/" in seen
        assert rows["web_panels.plan"].status is Status.OK
        assert "no health endpoint configured" in rows["web_panels.plan"].message

    async def test_custom_panel_without_url_is_skipped(self):
        rows = await _run(_cfg({"broken": {"label": "BROKEN"}}))
        assert "web_panels.broken" not in rows

    async def test_disabled_custom_panel_is_not_probed(self):
        """A url-backed block the build switched off (a tab this render does
        not select) is no more a panel to probe than a disabled builtin."""
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        rows = await _run(
            _cfg({"beam": {"label": "BEAM", "url": "http://localhost:10920", "enabled": False}}),
            handler=handler,
        )
        assert "web_panels.beam" not in rows
        assert not any("10920" in url for url in seen)

    async def test_row_names_are_category_prefixed_with_the_panel_id(self):
        """`<category>.<id>` so the dashboard's fmtName() strips the prefix."""
        rows = await _run(_cfg({"channel-finder": True}))
        assert "web_panels.channel_finder" in rows


class TestStatusMapping:
    async def test_reachable_panel_is_ok_with_latency(self):
        rows = await _run(_cfg({"ariel": True}))
        row = rows["web_panels.ariel"]
        assert row.status is Status.OK
        assert row.value == "up"
        assert row.latency_ms is not None
        assert "LOGBOOK" in row.message

    async def test_unreachable_panel_warns_and_never_raises(self):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        rows = await _run(_cfg({"ariel": True}), handler=handler)
        row = rows["web_panels.ariel"]
        assert row.status is Status.WARNING
        assert row.value == "offline"
        assert "unreachable" in row.message
        assert "web.panels" in row.details

    @pytest.mark.parametrize("code", [500, 503])
    async def test_server_error_is_degraded_for_both_probe_kinds(self, code):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(code)

        rows = await _run(
            _cfg(
                {
                    "ariel": True,
                    "plan": {"url": _PLAN_URL, "path": "/plan/"},
                }
            ),
            handler=handler,
        )
        assert rows["web_panels.ariel"].status is Status.WARNING
        assert rows["web_panels.plan"].status is Status.WARNING
        assert rows["web_panels.ariel"].value == "degraded"

    async def test_health_endpoint_must_answer_2xx_but_a_path_probe_need_not(self):
        """A 404 fails a declared health contract; a panel path may legitimately 404-free.

        The stand-in only asserts "something is listening", so any non-5xx
        answer counts — that is the whole difference between the two kinds.
        """

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(404)

        rows = await _run(
            _cfg(
                {
                    "ariel": True,
                    "plan": {"url": _PLAN_URL, "path": "/plan/"},
                }
            ),
            handler=handler,
        )
        assert rows["web_panels.ariel"].status is Status.WARNING
        assert rows["web_panels.plan"].status is Status.OK


class TestDeploymentLabels:
    """A row names a panel the way the deployment does (``web.panels.<id>.label``)."""

    async def test_a_renamed_builtin_panel_is_reported_under_its_own_name(self):
        rows = await _run(
            _cfg({"ariel": {"enabled": True, "label": "Logbook"}, "okf": True}),
            handler=lambda _request: httpx.Response(503),
        )

        assert rows["web_panels.ariel"].message.startswith("Logbook")
        assert rows["web_panels.okf"].message.startswith("KNOWLEDGE")

    async def test_a_renamed_sidecar_panel_is_reported_under_its_own_name(self, tmp_path):
        rows = await _run(_cfg({"jupyter": {"label": "Notes"}}), shared_root=tmp_path)

        assert rows["web_panels.jupyter"].message.startswith("Notes: not probed")


class TestBuiltinAddressResolution:
    """The probe must resolve addresses through the one canonical resolver.

    Re-deriving host/port from the config section alone made the multi-user
    deployment unprobeable: compose exports ``OSPREY_<CONFIG_KEY>_PORT`` per user
    (per-user containers share the host network namespace), so the panel listens
    on the env port while the probe knocked on the config port.
    """

    async def test_port_env_override_is_honoured(self, monkeypatch):
        monkeypatch.setenv("OSPREY_ARIEL_PORT", str(_MOVED_ARIEL_PORT))
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        cfg = _cfg({"ariel": True}, ariel={"web": {"port": default_port("ariel")}})
        await _run(cfg, handler=handler)

        assert f"http://127.0.0.1:{_MOVED_ARIEL_PORT}/health" in seen
        assert f"http://127.0.0.1:{default_port('ariel')}/health" not in seen

    async def test_port_env_override_applies_to_flat_sections_too(self, monkeypatch):
        """`okf` reads its port straight off `facility_knowledge`, not a subkey."""
        monkeypatch.setenv("OSPREY_FACILITY_KNOWLEDGE_PORT", str(_MOVED_OKF_PORT))
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        await _run(
            _cfg({"okf": True}, facility_knowledge={"port": default_port("okf")}),
            handler=handler,
        )

        assert f"http://127.0.0.1:{_MOVED_OKF_PORT}/health" in seen

    async def test_panel_id_namespace_is_read_from_the_registry(self):
        """Every built-in panel id resolves to a registry entry — no local table.

        The health category's own copy of the panel-id → registry-key map had
        already drifted from the CLI's copy (it carried an `artifacts` entry the
        CLI omitted). Derived from the registry, the two cannot disagree.

        Sidecar panels are the one class outside that map: nothing launches them
        from a config section, so they carry no registry key and are never
        probed at an address.
        """
        from osprey.profiles.web_panels import BUILTIN_PANELS, SIDECAR_PANELS
        from osprey.registry.web import PANEL_ID_TO_REGISTRY_KEY

        assert set(PANEL_ID_TO_REGISTRY_KEY) | set(SIDECAR_PANELS) == BUILTIN_PANELS


class TestSidecarPanels:
    """A panel the web terminal serves itself is reported, never probed."""

    async def test_an_enabled_sidecar_with_no_record_gets_a_skip_row(self, tmp_path):
        """Skip, not OK: this category never established the sidecar is up.

        The sidecar has no address of its own — it is reached through the
        terminal's panel proxy — so an OK row would assert a liveness nothing
        here measured, and a warning would call every terminal-less host broken.
        """
        rows = await _run(_cfg({"jupyter": True}), shared_root=tmp_path)
        row = rows["web_panels.jupyter"]

        assert row.status is Status.SKIP
        assert row.message == (
            "JUPYTER: not probed — served inside the web terminal, which has recorded no start"
        )

    async def test_a_recorded_failure_is_a_warning_with_the_ruled_sentence(self, tmp_path):
        status = SidecarStatus.failed("boom")
        write_status(tmp_path, "jupyter", status)

        row = (await _run(_cfg({"jupyter": True}), shared_root=tmp_path))["web_panels.jupyter"]

        assert row.status is Status.WARNING
        assert row.message == "JUPYTER failed to start: boom"
        assert row.value == "failed"
        assert row.details == (
            f"Recorded by the web terminal at {status.recorded_at}. Opening the JUPYTER tab "
            "starts it again; the terminal log has the sidecar's last error lines."
        )

    async def test_a_recorded_start_in_progress_is_a_skip(self, tmp_path):
        write_status(tmp_path, "jupyter", SidecarStatus.starting())

        row = (await _run(_cfg({"jupyter": True}), shared_root=tmp_path))["web_panels.jupyter"]

        assert row.status is Status.SKIP
        assert row.message == "JUPYTER: starting — reported by the web terminal"

    async def test_a_recorded_running_sidecar_is_a_skip_that_claims_no_liveness(self, tmp_path):
        """A record is the terminal's claim, and can outlive a terminal that crashed."""
        status = SidecarStatus.running()
        write_status(tmp_path, "jupyter", status)

        row = (await _run(_cfg({"jupyter": True}), shared_root=tmp_path))["web_panels.jupyter"]

        assert row.status is Status.SKIP
        assert row.message == "JUPYTER: started — not probed, served inside the web terminal"
        assert status.recorded_at in row.details

    async def test_a_damaged_record_reads_as_no_record(self, tmp_path):
        path = status_path(tmp_path, "jupyter")
        path.parent.mkdir(parents=True)
        path.write_text('{"state": "failed"')

        row = (await _run(_cfg({"jupyter": True}), shared_root=tmp_path))["web_panels.jupyter"]

        assert row.status is Status.SKIP
        assert "has recorded no start" in row.message

    async def test_the_record_is_read_from_the_configured_agent_data_root(self, tmp_path):
        cfg = _cfg(
            {"jupyter": True},
            project_root=str(tmp_path),
            agent_data={"base_dir": "var/agent_data"},
        )
        write_status(
            (tmp_path / "var" / "agent_data").resolve(), "jupyter", SidecarStatus.failed("boom")
        )

        row = (await _run(cfg))["web_panels.jupyter"]

        assert row.status is Status.WARNING
        assert row.message == "JUPYTER failed to start: boom"

    async def test_disabled_sidecar_gets_no_row(self):
        rows = await _run(_cfg({"jupyter": {"enabled": False}}))

        assert "web_panels.jupyter" not in rows

    async def test_sidecar_is_never_fetched(self):
        """No request leaves the category for a sidecar panel."""
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            return httpx.Response(200)

        await _run(_cfg({"jupyter": True}), handler=handler)

        # Only the universal artifacts panel is probed.
        assert seen == [f"http://127.0.0.1:{default_port('artifact')}/health"]


class TestMisplacedConfigKeys:
    """A key at the wrong nesting depth is reported, never silently ignored."""

    async def test_wrong_depth_port_is_reported_not_silently_ignored(self):
        """`ariel.port` (correct: `ariel.web.port`) must not read back as the port."""
        rows = await _run(_cfg({"ariel": True}, ariel={"port": 9999}))
        row = rows["web_panels.ariel"]
        assert row.status is Status.WARNING
        assert row.value == "misconfigured"
        assert "ariel.port" in row.details
        assert "ariel.web.port" in row.details

    async def test_wrong_depth_on_a_flat_section_is_reported(self):
        """`artifact_server.web.port` is inert — the section is read flat."""
        rows = await _run(_cfg({}, artifact_server={"web": {"port": 9999}}))
        row = rows["web_panels.artifacts"]
        assert row.value == "misconfigured"
        assert "artifact_server.web.port" in row.details

    async def test_a_misconfigured_panel_does_not_suppress_the_others(self):
        rows = await _run(_cfg({"ariel": True, "okf": True}, ariel={"auto_launch": False}))
        assert rows["web_panels.ariel"].value == "misconfigured"
        assert rows["web_panels.okf"].value == "up"


class TestEventLoopRow:
    """The web terminal's own row: stalls of its event loop in the last hour."""

    @staticmethod
    def _stalls(monkeypatch, summary):
        monkeypatch.setattr(web_panels_module, "recent_stalls", lambda: summary)

    async def test_outside_a_web_terminal_there_is_no_row(self, monkeypatch):
        self._stalls(monkeypatch, None)
        rows = await _run(_cfg({"artifacts": True}))
        assert "web_panels.event_loop" not in rows

    async def test_a_watched_loop_without_stalls_is_ok(self, monkeypatch):
        self._stalls(monkeypatch, StallSummary(0, 0.0))
        row = (await _run(_cfg({"artifacts": True})))["web_panels.event_loop"]
        assert row.status is Status.OK
        assert row.message == "Web terminal: event loop not held in the last 60 min"
        assert row.value == "no stalls"

    async def test_stalls_are_a_warning_with_count_and_longest(self, monkeypatch):
        self._stalls(monkeypatch, StallSummary(3, 3.44))
        row = (await _run(_cfg({"artifacts": True})))["web_panels.event_loop"]
        assert row.status is Status.WARNING
        assert row.message == "Web terminal: 3 stalls in the last 60 min, longest 3.4 s"
        assert row.value == "3 stalls, longest 3.4 s"

    async def test_one_stall_reads_in_the_singular(self, monkeypatch):
        self._stalls(monkeypatch, StallSummary(1, 0.8))
        row = (await _run(_cfg({"artifacts": True})))["web_panels.event_loop"]
        assert row.message == "Web terminal: 1 stall in the last 60 min, longest 0.8 s"

    async def test_the_row_is_reported_when_no_panel_is_configured(self, monkeypatch):
        self._stalls(monkeypatch, StallSummary(0, 0.0))
        assert set(await _run({})) == {"web_panels.event_loop"}


class TestRegistration:
    def test_category_is_registered_and_config_dependent(self):
        """Registered as a core category, and degrades when config is unavailable."""
        from osprey.health.core import CORE_CATEGORY_NAMES, get_core_category_factory
        from osprey.health.records import CONFIG_DEPENDENT

        assert "web_panels" in CORE_CATEGORY_NAMES
        assert get_core_category_factory("web_panels") is web_panels
        assert "web_panels" in CONFIG_DEPENDENT

    async def test_none_config_yields_no_rows(self):
        assert await _run(None) == {}
