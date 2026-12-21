"""Unit tests for the ``osprey sim`` CLI, focused on the ``--now`` anchor.

The ``--now`` / ``OSPREY_SIM_NOW`` passthrough freezes the apply-time anchor T0
so seeded logbook dates are reproducible for documentation screenshots. These
tests assert the CLI threads the parsed anchor into
:func:`osprey.simulation.apply.apply_scenarios` without touching a real DB.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from osprey.cli.sim import sim_group
from tests._simulator_view import write_scenarios_view
from tests.cli._lifecycle_build import STUB_CONFIG, stub_build

# ``archiver`` is None here for the same reason ``load_config`` returns {}: this
# project declares no stored archive, so the rebuild has nothing to report, and
# no identity gets a sidebar history, so no session seed is written.
_FAKE_RESULT = SimpleNamespace(
    active=["nominal"],
    logbook_seeded=0,
    ingested_entries=0,
    archiver=None,
    session_seeds=(),
    no_effect=(),
)


@pytest.fixture
def deployment(lifecycle_repo: Path) -> Path:
    """An exemplar repo with a render and its simulator view, ready for ``sim`` to discover.

    ``sim`` resolves its deployment before it parses anything, so the anchor
    passthrough under test is only reachable from inside a real repo — a bare
    directory with a ``config.yml`` in it is not a deployment.
    """
    write_scenarios_view(stub_build(lifecycle_repo), {"nominal": {}})
    return lifecycle_repo


def _invoke(deployment: Path, args, env=None):
    """Run ``sim`` against *deployment* with the parts under test isolated.

    ``load_config`` is stubbed to ``{}`` (no ariel → no purge prompt) and
    ``apply_scenarios`` mocked, so what reaches the assertions is the CLI's own
    anchor handling and nothing else. ``--repo`` rather than a chdir: these
    tests care about the anchor, and naming the repo keeps the discovery step
    from being a second thing that can fail here.
    """
    with (
        patch("osprey.cli.sim.load_config", return_value={}),
        patch("osprey.simulation.apply.apply_scenarios", return_value=_FAKE_RESULT) as apply_mock,
    ):
        result = CliRunner().invoke(sim_group, [*args, "--repo", str(deployment)], env=env or {})
    return result, apply_mock


def test_apply_now_threads_aware_anchor(deployment):
    result, apply_mock = _invoke(
        deployment, ["apply", "nominal", "--yes", "--now", "2024-03-18T12:00:00"]
    )
    assert result.exit_code == 0, result.output
    now = apply_mock.call_args.kwargs["now"]
    assert isinstance(now, datetime)
    assert now.tzinfo is not None, "naive --now must be given the facility timezone"
    assert (now.year, now.month, now.day, now.hour) == (2024, 3, 18, 12)


def test_apply_now_is_stamped_with_the_renders_zone_not_utc(lifecycle_repo):
    """A naive ``--now`` takes the DEPLOYMENT's zone, not whatever resolves.

    ``tzinfo is not None`` cannot catch the failure this guards: an unanchored
    process falls back to UTC, which is aware, non-``None``, and wrong. Only a
    repo whose render names a real zone tells the two apart — which is also why
    the bug survived so long in the deploy path, where the fallback and the
    configured default happened to agree.

    ``sim`` runs entirely on the host, so nothing injects ``CONFIG_FILE`` for it
    and its working directory is the repo root, which holds no ``config.yml``.
    The zone therefore has to come from the render this verb resolved.
    """
    build = stub_build(
        lifecycle_repo,
        config=STUB_CONFIG + "system:\n  timezone: America/Los_Angeles\n",
    )
    write_scenarios_view(build, {"nominal": {}})

    with patch("osprey.simulation.apply.apply_scenarios", return_value=_FAKE_RESULT) as apply_mock:
        result = CliRunner().invoke(
            sim_group,
            [
                "apply",
                "nominal",
                "--yes",
                "--now",
                "2024-03-18T12:00:00",
                "--repo",
                str(lifecycle_repo),
            ],
        )

    assert result.exit_code == 0, result.output
    assert str(apply_mock.call_args.kwargs["now"].tzinfo) == "America/Los_Angeles"


def test_apply_now_from_env(deployment):
    result, apply_mock = _invoke(
        deployment, ["apply", "nominal", "--yes"], env={"OSPREY_SIM_NOW": "2024-03-18T12:00:00"}
    )
    assert result.exit_code == 0, result.output
    now = apply_mock.call_args.kwargs["now"]
    assert now is not None
    assert (now.year, now.month, now.day, now.hour) == (2024, 3, 18, 12)


def test_apply_flag_overrides_env(deployment):
    result, apply_mock = _invoke(
        deployment,
        ["apply", "nominal", "--yes", "--now", "2025-01-02T03:00:00"],
        env={"OSPREY_SIM_NOW": "2024-03-18T12:00:00"},
    )
    assert result.exit_code == 0, result.output
    now = apply_mock.call_args.kwargs["now"]
    assert (now.year, now.month, now.day, now.hour) == (2025, 1, 2, 3)


def test_apply_without_now_passes_none(deployment):
    result, apply_mock = _invoke(deployment, ["apply", "nominal", "--yes"])
    assert result.exit_code == 0, result.output
    assert apply_mock.call_args.kwargs["now"] is None


def test_apply_now_invalid_iso_errors(deployment):
    result, apply_mock = _invoke(deployment, ["apply", "nominal", "--yes", "--now", "not-a-date"])
    assert result.exit_code != 0
    assert "not valid ISO-8601" in result.output
    apply_mock.assert_not_called()


def test_apply_help_shows_now():
    result = CliRunner().invoke(sim_group, ["apply", "--help"])
    assert result.exit_code == 0
    assert "--now" in result.output
    assert "OSPREY_SIM_NOW" in result.output


class TestPerStoreOptOuts:
    """Each store can be left alone on its own, and ``--no-seed`` covers both.

    Applying a scenario writes to two places — the logbook database and the
    stored archive — and there are real reasons to skip either one: no database
    running, or an archive somebody is mid-way through inspecting. The flags are
    only useful if they actually reach ``apply_scenarios``, which is what these
    pin.
    """

    def test_by_default_both_stores_are_seeded(self, deployment):
        _, apply_mock = _invoke(deployment, ["apply", "nominal", "--yes"])
        assert apply_mock.call_args.kwargs["seed_logbook"] is True
        assert apply_mock.call_args.kwargs["seed_archive"] is True

    @pytest.mark.parametrize(
        ("flag", "seed_logbook", "seed_archive"),
        [
            ("--no-seed-logbook", False, True),
            ("--no-seed-archiver", True, False),
            # The pre-existing flag kept its meaning: telemetry only.
            ("--no-seed", False, False),
        ],
        ids=["no-seed-logbook", "no-seed-archiver", "no-seed"],
    )
    def test_a_no_seed_flag_reaches_apply_scenarios(
        self, deployment, flag, seed_logbook, seed_archive
    ):
        _, apply_mock = _invoke(deployment, ["apply", "nominal", "--yes", flag])
        assert apply_mock.call_args.kwargs["seed_logbook"] is seed_logbook
        assert apply_mock.call_args.kwargs["seed_archive"] is seed_archive

    def test_the_flags_are_documented(self):
        result = CliRunner().invoke(sim_group, ["apply", "--help"])
        assert "--no-seed-logbook" in result.output
        assert "--no-seed-archiver" in result.output


def test_apply_says_a_logbook_with_ingested_entries_was_left_alone(deployment):
    """Apply keeps a logbook that holds ingested facility entries and says so."""
    from osprey.simulation.apply import ApplyResult

    kept = ApplyResult(active=("nominal",), logbook_seeded=0, purged=False, ingested_entries=1204)
    with (
        patch(
            "osprey.cli.sim.load_config",
            return_value={"ariel": {"database": {"uri": "postgresql://unused"}}},
        ),
        patch("osprey.simulation.apply.apply_scenarios", return_value=kept),
    ):
        result = CliRunner().invoke(
            sim_group, ["apply", "nominal", "--yes", "--repo", str(deployment)]
        )

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert "(logbook unchanged: it holds 1,204 entries ingested from a facility logbook)" in [
        line.strip() for line in lines
    ]
    assert not any("Seeded" in line for line in lines)


@pytest.mark.parametrize(("ingested", "asked"), [(0, True), (3, False)])
def test_apply_asks_before_a_purge_only_when_one_will_happen(deployment, ingested, asked):
    """A logbook with ingested facility entries is not purged, so apply does not ask."""

    async def _purge_info(_config, *, store_deadline_s=None):  # noqa: ARG001 - the signature it stands in for
        return SimpleNamespace(entry_count=40)

    async def _ingested(_config, *, store_deadline_s=None):  # noqa: ARG001 - the signature it stands in for
        return ingested

    with (
        patch(
            "osprey.cli.sim.load_config",
            return_value={"ariel": {"database": {"uri": "postgresql://unused"}}},
        ),
        patch("osprey.services.ariel_search.cli_operations.get_purge_info", _purge_info),
        patch("osprey.services.ariel_search.cli_operations.ingested_entry_count", _ingested),
        patch("osprey.simulation.apply.apply_scenarios", return_value=_FAKE_RESULT),
    ):
        result = CliRunner().invoke(
            sim_group,
            ["apply", "nominal", "--no-seed-archiver", "--repo", str(deployment)],
            input="y\n",
        )

    assert result.exit_code == 0, result.output
    assert ("This will PURGE 40 existing logbook entries" in result.output) is asked


#: The store a preflight hands back for a project that declares one.
_STORE = {"host": "localhost", "port": 27017, "database": "archive", "collection": "samples"}


def _invoke_with_store(deployment: Path, args, *, seeded: bool | None):
    with (
        patch("osprey.cli.sim.load_config", return_value={}),
        patch("osprey.simulation.apply.preflight_archive_rewrite", return_value=_STORE),
        patch("osprey.simulation.apply.archive_seeded", return_value=seeded),
        patch("osprey.simulation.apply.apply_scenarios", return_value=_FAKE_RESULT) as apply_mock,
    ):
        outcome = CliRunner().invoke(sim_group, [*args, "--repo", str(deployment)], input="n\n")
    return outcome, apply_mock


def test_apply_asks_for_the_destructive_steps_by_name(deployment):
    """``apply_scenarios`` replaces nothing by default: the command asks for both."""
    result, apply_mock = _invoke(deployment, ["apply", "nominal", "--yes"])

    assert result.exit_code == 0, result.output
    assert apply_mock.call_args.kwargs["seed_sessions"] is True
    assert apply_mock.call_args.kwargs["rebuild"] is True


@pytest.mark.parametrize(("seeded", "asked"), [(True, True), (None, True), (False, False)])
def test_apply_asks_before_a_rebuild_only_of_a_seeded_store(deployment, seeded, asked):
    """A store no deploy has seeded holds nothing to lose, so there is nothing to confirm."""
    result, apply_mock = _invoke_with_store(deployment, ["apply", "nominal"], seeded=seeded)

    assert ("REBUILD" in result.output) is asked
    assert apply_mock.called is not asked
    assert result.exit_code == (1 if asked else 0), result.output


def test_apply_says_when_and_how_the_past_sessions_are_replaced(deployment):
    done = SimpleNamespace(**{**vars(_FAKE_RESULT), "session_seeds": (Path("seed.json"),)})
    with (
        patch("osprey.cli.sim.load_config", return_value={}),
        patch("osprey.simulation.apply.apply_scenarios", return_value=done),
    ):
        result = CliRunner().invoke(
            sim_group, ["apply", "nominal", "--yes", "--repo", str(deployment)]
        )

    assert result.exit_code == 0, result.output
    assert "next session listing" in result.output
    assert "once nothing holds it" in result.output


def test_apply_notes_a_session_seed_that_could_not_be_written(deployment):
    result, _ = _invoke(deployment, ["apply", "nominal", "--yes"])

    assert result.exit_code == 0, result.output
    assert "no session seed could be written" in result.output


def test_apply_that_stops_after_activation_says_so(deployment):
    from osprey.simulation.apply import ApplyIncompleteError

    message = "Changed: the active set.\nRun `osprey sim apply burst --target va` to finish."
    with (
        patch("osprey.cli.sim.load_config", return_value={}),
        patch(
            "osprey.simulation.apply.apply_scenarios",
            side_effect=ApplyIncompleteError(message),
        ),
    ):
        result = CliRunner().invoke(
            sim_group, ["apply", "nominal", "--yes", "--repo", str(deployment)]
        )

    assert result.exit_code == 1
    assert "applied in part" in result.output
    assert "Changed: the active set." in result.output
    assert "osprey sim apply burst --target va" in result.output


def test_apply_names_what_has_no_effect_one_line_each(deployment):
    from osprey.simulation.no_effect import NoEffect

    items = (
        NoEffect("line-gone", "errors", "LINE", "model not simulated", ("devices.LINE/Q1",)),
        NoEffect(
            "line-gone",
            "channel_faults",
            "LINE",
            "model not simulated",
            ("LINE:Q1:SP", "LINE:Q2:SP"),
            fault="unreachable",
        ),
    )
    done = SimpleNamespace(**{**vars(_FAKE_RESULT), "no_effect": items})
    with (
        patch("osprey.cli.sim.load_config", return_value={}),
        patch("osprey.simulation.apply.apply_scenarios", return_value=done),
    ):
        result = CliRunner().invoke(
            sim_group, ["apply", "nominal", "--yes", "--repo", str(deployment)]
        )

    assert result.exit_code == 0, result.output
    lines = [line.strip() for line in result.output.splitlines()]
    assert lines[lines.index("✓ Active scenarios: nominal") + 1 :][:2] == [
        "(line-gone: errors at 1 location have no effect (model LINE not simulated): "
        "devices.LINE/Q1)",
        "(line-gone: 2 unreachable channel faults have no effect (model LINE not simulated): "
        "LINE:Q1:SP, LINE:Q2:SP)",
    ]
