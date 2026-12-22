"""Simulation scenario CLI commands.

Thin CLI wrappers over the simulation engine and
:func:`osprey.simulation.apply.apply_scenarios`.

These commands find their deployment the way every repo-scoped verb does —
walk up from the working directory to the nearest ``profile.yml``, or start
from ``--repo`` — so they work from any subdirectory of the repo rather than
only from its root. Three directories come out of that one decision and they
are genuinely different files:

- the render (``build/``) holds ``config.yml`` and the simulator view
  ``data/simulator/`` that every command reads;
- the repo root anchors ``var/agent_data/simulation/``, where the mutable
  active-scenario state lives, because a scenario switch has to survive
  ``osprey build`` wiping the render; each simulator instance holds a set of
  its own there, and ``--target`` names whose (see
  :mod:`osprey.simulation.targets`);
- the repo root also holds the ``.env`` the stored archive's password is read
  from.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from osprey.cli import output
from osprey.simulation.targets import SIMULATOR_TARGETS
from osprey_connectors.config import load_config
from osprey_connectors.logger import get_logger
from osprey_connectors.types import CONTROL_TARGETS

from .repo_resolver import find_repo_root, repo_option

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    from osprey.services.ariel_search.cli_operations import PurgeInfo
    from osprey.simulation.no_effect import NoEffect
    from osprey_connectors.simulation.view import SimulatorView

logger = get_logger("sim")

#: Seconds ``osprey sim`` gives the ARIEL store to answer each time it opens it.
_STORE_DEADLINE_S = 30.0


def _parse_now(now_iso: str) -> datetime:
    """Parse an ISO-8601 ``--now`` apply time into an aware datetime.

    A naive value takes the facility timezone — the same zone
    :func:`osprey.simulation.apply.apply_scenarios` resolves seeded logbook
    time-of-day into — so a bare ``2024-03-18T12:00:00`` freezes the narrative
    on the facility clock rather than silently landing in UTC.
    """
    try:
        applied_at = datetime.fromisoformat(now_iso)
    except ValueError:
        output.fail(
            f"The --now value {now_iso!r} is not valid ISO-8601",
            "An instant looks like 2024-03-18T12:00:00.",
        )
        raise SystemExit(1) from None
    if applied_at.tzinfo is None:
        from osprey_connectors.config import get_facility_timezone

        applied_at = applied_at.replace(tzinfo=get_facility_timezone())
    return applied_at


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_deployment(repo: Path | None) -> tuple[Path, dict]:
    """Return ``(repo_root, config)`` for the deployment being acted on.

    The repo root is what every path here anchors on, because it is what
    ``project_root`` means in the rendered config — the value the in-process
    connectors resolve their own model and state against at runtime. Anchoring
    the CLI anywhere else would let ``sim apply`` write an active-scenario file
    that the running connectors never read.

    Exits with a clear message when the repo carries no render, the one state
    these commands cannot work in: ``config.yml`` is what names the simulation
    model, the state directory, and the ARIEL logbook.

    The render is also anchored as this process's config for the rest of the
    command. These verbs run wholly on the host, so nothing injects
    ``CONFIG_FILE`` the way compose does for a container, and the working
    directory is a repo root that holds no ``config.yml`` — every unqualified
    lookup a scenario apply makes would otherwise answer from defaults. The
    facility timezone is the one that bites: it decides what wall-clock a
    seeded logbook entry lands on, and the fallback is a plausible-looking UTC
    rather than an error. Unwound with the click context, so the anchor cannot
    outlive the verb (see :func:`~osprey_connectors.config.config_anchored_at`).

    Raises:
        RepoNotFoundError: When no ``profile.yml`` encloses the search start.
    """
    from osprey_connectors.config import config_anchored_at
    from osprey_connectors.workspace import BUILD_DIR_NAME, rendered_config_path

    repo_root = find_repo_root(repo)
    config_path = rendered_config_path(repo_root)
    if not config_path.is_file():
        output.fail(
            f"No build found at {repo_root / BUILD_DIR_NAME}",
            "The scenarios are created by the build.",
            "run 'osprey build' first",
        )
        raise SystemExit(1)
    click.get_current_context().with_resource(config_anchored_at(config_path))
    return repo_root, load_config(str(config_path))


#: ``--target`` of the commands that read or write a scenario set.
_target_option = click.option(
    "--target",
    type=click.Choice(SIMULATOR_TARGETS),
    default=None,
    help=(
        "The simulator instance whose scenario set is meant: va, or standin for the "
        "live stand-in. Defaults to the default target when that is one of the two, "
        "else va; refused when that default is the stand-in and none is deployed."
    ),
)


def _resolve_sim_target(
    config: dict, repo_root: Path, target: str | None
) -> tuple[str, bool, bool]:
    """The simulator target a command acts on, whether its lines name it, and whether it is shared.

    A command that names none acts on the default target when that is a
    simulator target, else on ``va``. The lines name the target
    when the caller did, or when the deployment runs more than one simulator
    instance; a deployment with one prints what it always did.

    The set is shared when the render on disk still mounts one scenario state
    into both instances (see
    :func:`~osprey.deployment.compose_generator.render_shares_scenario_state`):
    both follow the ``va`` set until the deployment is built again, so a command
    that names no target acts on that set and its lines say so.

    Exits with the fix when the target is ``standin`` on a deployment that runs
    no stand-in, or whose render gives the stand-in no set of its own: a set
    written there would be read by nothing. That holds as well when the target
    is ``standin`` only because it is the default target: the command is
    refused rather than moved to ``va`` without saying so.
    """
    from osprey.deployment.compose_generator import render_shares_scenario_state
    from osprey.simulation.targets import (
        SIMULATOR_SERVICES,
        default_simulator_target,
        deployed_simulator_targets,
    )
    from osprey_connectors.types import TARGET_STANDIN, TARGET_VA

    deployed = deployed_simulator_targets(config)
    if target == TARGET_STANDIN and TARGET_STANDIN not in deployed:
        output.fail(
            "This deployment runs no live stand-in",
            f"`{SIMULATOR_SERVICES[TARGET_STANDIN]}` is not one of its deployed services, "
            "so no simulator instance reads that scenario set.",
            f"use --target {TARGET_VA}, or state `virtual_accelerator.standin: true` in "
            "the profile and run 'osprey build'",
        )
        raise SystemExit(1)
    shared = len(deployed) > 1 and render_shares_scenario_state(config, repo_root)
    if shared and target == TARGET_STANDIN:
        output.fail(
            "The stand-in has no scenario set of its own yet",
            "This render mounts one scenario state into both simulator instances, so the "
            f"stand-in follows the {TARGET_VA} set.",
            f"run 'osprey build', then 'osprey up'; or use --target {TARGET_VA} to change "
            "the set both follow",
        )
        raise SystemExit(1)
    if shared:
        return TARGET_VA, False, True
    resolved = default_simulator_target(config) if target is None else target
    if resolved == TARGET_STANDIN and TARGET_STANDIN not in deployed:
        output.fail(
            "The default target is the stand-in, which this deployment does not run",
            "With no --target the command would act on the stand-in's scenario set, "
            "which no simulator instance here reads.",
            f"name the set with --target {TARGET_VA}",
        )
        raise SystemExit(1)
    return resolved, target is not None or len(deployed) > 1, False


#: Said by a command that acted on a set both simulator instances still follow.
_SHARED_SET_NOTE = (
    "(both simulator instances follow this set: run 'osprey build', then 'osprey up', "
    "to give each a set of its own)"
)


def _require_readable_state(config: dict, repo_root: Path) -> None:
    """Exit with the fix when an active-scenario file is one an older OSPREY wrote."""
    from osprey.simulation.targets import scenario_state_refusal

    refusal = scenario_state_refusal(config, repo_root)
    if refusal is not None:
        output.fail("The active scenarios cannot be read", refusal)
        raise SystemExit(1)


def _require_simulator_view(repo_root: Path) -> SimulatorView:
    """The simulator view of the repo's render, ``<render>/data/simulator``.

    Exits with a clear message when the render carries none, or carries one
    an older OSPREY wrote.
    """
    from osprey_connectors.simulation.view import SCHEMAS, SimulatorView, ViewSchemaError

    try:
        view = SimulatorView.find(repo_root)
        if view is not None:
            for name in SCHEMAS:
                view.document(name)
            view.models()
    except ViewSchemaError as exc:
        output.fail("The simulator view is from another OSPREY", str(exc))
        raise SystemExit(1) from None
    if view is None:
        output.fail(
            f"No simulator view in {SimulatorView.path_for_project(repo_root)}",
            "The simulator view is written by the build.",
            "run 'osprey build' first",
        )
        raise SystemExit(1)
    return view


def format_model_status(status: str) -> str:
    """A model's status as one line reads it: ``ok``, ``no_deck …`` or ``FAILED: <error>``."""
    from osprey.simulation.status import MODEL_NO_DECK, MODEL_OK, model_state

    state = model_state(status)
    if state == MODEL_OK:
        return status
    if state == MODEL_NO_DECK:
        return f"{status} (not built by design; its channels are the texture's)"
    return f"FAILED: {status}"


def _report_no_effect(items: Sequence[NoEffect], indent: str = "") -> None:
    """Print what the active set states that has no effect here, one line each.

    ``sim apply``, ``sim status`` and ``sim list`` print the same lines, read off
    the simulator view by :func:`~osprey.simulation.no_effect.without_effect`.
    """
    for item in items:
        output.note(f"{indent}({item.line()})")


def _view_scenarios(view: SimulatorView) -> dict[str, Any]:
    """The view's scenarios by name."""
    return {str(scenario["name"]): scenario for scenario in view.scenarios()}


def _conflict_records(log: Path) -> list[dict[str, Any]]:
    """The conflict records a model log holds, in file order; none when it is absent."""
    from osprey_connectors.simulation.state import CONFLICT_EVENT

    try:
        text = log.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    records: list[dict[str, Any]] = []
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("event") == CONFLICT_EVENT:
            records.append(record)
    return records


def _confirm_archive_rewrite(store: dict) -> None:
    """Warn before replacing stored history, and let the user back out.

    The archive is *stored data*, and the rebuild is not additive: the whole
    generated history is recomputed under the applied set, and every sample a
    recorder took from the running machine before the apply is deleted. That is
    the documented behaviour (one timeline, told by the active set) but it is not
    something to do to someone's data without saying so first.

    The caller passes the store the preflight already resolved, and skips this
    entirely when the project has none: there is nothing to lose and nothing to
    decide, and a prompt about a store that does not exist trains people to hit
    enter.
    """
    output.report(
        f"This will REBUILD the stored archive "
        f"({store['host']}:{store['port']}/{store['database']}.{store['collection']}) "
        f"for the applied set, deleting the recorded history it holds."
    )
    click.confirm("Continue?", abort=True)


# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------


@click.group("sim")
def sim_group() -> None:
    """Simulation scenario commands.

    List, inspect, and apply the scenarios of the build's simulator view.
    Applying a set composes their telemetry overlays and seeds their logbook
    entries into ARIEL.
    """


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@sim_group.command("list")
@repo_option
@_target_option
def list_command(repo: Path | None, target: str | None) -> None:
    """List available scenarios (the active set is marked with *).

    Each simulator instance has an active set of its own; --target names whose
    is marked.
    """
    from osprey.simulation.no_effect import without_effect
    from osprey.simulation.targets import active_scenarios
    from osprey_connectors.simulation.state import resolve_active_scenarios

    repo_root, config = _resolve_deployment(repo)
    view = _require_simulator_view(repo_root)
    _require_readable_state(config, repo_root)
    target, named, shared = _resolve_sim_target(config, repo_root, target)
    active = resolve_active_scenarios(active_scenarios(config, repo_root, target))
    scenarios = _view_scenarios(view)
    if named:
        output.report(f"active set of {target}:")
    elif shared:
        output.report("active set of both simulator instances:")
    for scenario in view.scenarios():
        name = str(scenario["name"])
        marker = "*" if name in active else " "
        output.report(f"{marker} {name}  (logbook: {'yes' if scenario.get('logbook') else 'no'})")
        if description := scenario.get("description"):
            # A second step in, on top of the one `note` already applies: the
            # marker column means the name itself does not start at column 0,
            # so a description one step in would line up under the marker
            # rather than under the name it describes.
            output.note(f"  {description}")
        if name in active:
            _report_no_effect(without_effect(scenarios, [name]), indent="  ")


@sim_group.command("status")
@repo_option
@click.option(
    "--target",
    type=click.Choice(CONTROL_TARGETS),
    default=None,
    help="The control target to report on. Defaults to the deployment's own.",
)
def status_command(repo: Path | None, target: str | None) -> None:
    """Show each simulated model's status and the log it writes.

    A model prints ``ok`` while it serves, ``no_deck`` when it names no deck
    and wires nothing (it is not built, by design), and ``FAILED`` with its
    error otherwise. The models the facility declares and this deployment
    does not run are listed on one line. The command exits 1 when any model
    failed.
    """
    from osprey.simulation.status import MODEL_FAILED, model_state, target_model_statuses
    from osprey_connectors.types import (
        STANDIN_TYPES,
        TRANSPORT_IN_PROCESS,
        connector_transport,
        resolve_control_system_type,
        resolve_target,
    )

    repo_root, config = _resolve_deployment(repo)
    section = config.get("control_system") or {}
    if target is None:
        connector_type = resolve_control_system_type(section)
    else:
        try:
            connector_type = resolve_target(section, target)
        except ValueError as exc:
            output.fail(f"The {target} target is not configured", str(exc))
            raise SystemExit(1) from None
    view = _require_simulator_view(repo_root)
    _require_readable_state(config, repo_root)
    models = [model.name for model in view.physics_models()]
    addresses = (
        None
        if connector_transport(section, connector_type) == TRANSPORT_IN_PROCESS
        else dict(view.status_addresses())
    )
    statuses = asyncio.run(target_model_statuses(section, target, models, addresses))
    active = _report_active_set(config, repo_root, connector_type)
    if active is not None:
        from osprey.simulation.no_effect import without_effect

        _report_no_effect(without_effect(_view_scenarios(view), active))
    failed: list[str] = []
    for model in models:
        output.report(f"{model}: {format_model_status(statuses[model])}")
        if model_state(statuses[model]) == MODEL_FAILED:
            failed.append(model)
    # The behaviour model is always run, so every model left out is a model the
    # facility declares and this deployment does not simulate.
    not_run = sorted(model.name for model in view.models() if not model.simulated)
    if not_run:
        output.report(
            f"not run here: {', '.join(not_run)} (their channels stay at their start values)"
        )

    from osprey_connectors.simulation.composite import log_dir

    logs = log_dir()
    if logs is not None:
        _report_logs(logs, models, connector_type in STANDIN_TYPES)
    if failed:
        raise SystemExit(1)


def _report_active_set(config: dict, repo_root: Path, connector_type: str) -> list[str] | None:
    """The active scenario set of the simulator instance a connector type reaches.

    ``None`` for a target that is no simulator instance. The set is printed only
    on a deployment that runs two instances; with one there is one set to speak
    of. On a render that still mounts one scenario state into both instances,
    the set is the one both follow.
    """
    from osprey.deployment.compose_generator import render_shares_scenario_state
    from osprey.simulation.targets import (
        HISTORY_TARGET,
        SIMULATOR_SERVICES,
        active_scenarios,
        deployed_simulator_targets,
    )
    from osprey_connectors.simulation.state import resolve_active_scenarios

    target = next((t for t, service in SIMULATOR_SERVICES.items() if service == connector_type), "")
    if not target:
        return None
    named = len(deployed_simulator_targets(config)) > 1
    if named and render_shares_scenario_state(config, repo_root):
        active = resolve_active_scenarios(active_scenarios(config, repo_root, HISTORY_TARGET))
        output.report(f"active scenarios on both simulator instances: {', '.join(active)}")
        return active
    active = resolve_active_scenarios(active_scenarios(config, repo_root, target))
    if named:
        output.report(f"active scenarios on {target}: {', '.join(active)}")
    return active


def _report_logs(logs: Path, models: list[str], standin: bool) -> None:
    """Print each model's log path and the conflict records it holds."""
    from osprey.utils.workspace import SIMULATOR_STANDIN_LOG_SUBDIR
    from osprey_connectors.simulation.state import format_conflict_record

    # The stand-in appends its model logs in its own subdirectory of the simulator
    # log directory, so the line and the records name the file its server writes.
    if standin:
        logs = logs / SIMULATOR_STANDIN_LOG_SUBDIR
    for model in models:
        log = logs / f"{model}.log"
        output.report(f"log: {log}")
        for record in _conflict_records(log):
            output.report(format_conflict_record(model, record))


@sim_group.command("reset")
@repo_option
@_target_option
def reset_command(repo: Path | None, target: str | None) -> None:
    """Put a simulator instance into its start state.

    Every model is rebuilt at the active scenarios and every client write is
    dropped, as after 'osprey sim apply' of the same set; the in-process
    simulator drops the writes it journalled too. The set and its apply time stay,
    and nothing stored is touched. --target names the instance.
    """
    from osprey.simulation.apply import NoActiveSetError, reset_target

    repo_root, config = _resolve_deployment(repo)
    _require_simulator_view(repo_root)
    _require_readable_state(config, repo_root)
    target, named, shared = _resolve_sim_target(config, repo_root, target)
    try:
        active = reset_target(config, repo_root, target)
    except NoActiveSetError:
        output.fail(
            f"No scenario set was ever applied to {target}",
            "A reset returns an instance to the start state of its active set.",
            f"run 'osprey sim apply nominal --no-seed --target {target}' to apply one",
        )
        raise SystemExit(1) from None

    on = f" on {target}" if named else ""
    output.report(f"✓ Reset{on}: " + ", ".join(active))
    output.note(
        "(every model rebuilt at the active scenarios and every client write dropped; "
        "nothing stored was touched)"
    )
    if shared:
        output.note(_SHARED_SET_NOTE)


@sim_group.command("apply")
@repo_option
@click.argument("names", nargs=-1, required=True)
@click.option(
    "--no-seed", is_flag=True, help="Change telemetry only; touch no stored data or past sessions."
)
@click.option("--no-seed-logbook", is_flag=True, help="Leave the logbook database untouched.")
@click.option("--no-seed-archiver", is_flag=True, help="Leave the stored archive untouched.")
@click.option("--yes", "-y", is_flag=True, help="Skip the confirmation prompts.")
@_target_option
@click.option(
    "--now",
    "now_iso",
    default=None,
    envvar="OSPREY_SIM_NOW",
    metavar="ISO8601",
    help=(
        "Set the apply time to an ISO-8601 instant "
        "(e.g. 2024-03-18T12:00:00) so seeded logbook dates are reproducible. "
        "A naive value takes the facility timezone. Defaults to wall-clock now. "
        "Falls back to the OSPREY_SIM_NOW environment variable."
    ),
)
def apply_command(
    repo: Path | None,
    names: tuple[str, ...],
    no_seed: bool,
    no_seed_logbook: bool,
    no_seed_archiver: bool,
    yes: bool,
    target: str | None,
    now_iso: str | None,
) -> None:
    """Activate scenarios NAMES and seed their stored data.

    Active scenarios must touch disjoint channel sets. Seeding purges and
    reseeds the ARIEL logbook, and rebuilds the stored archive: its generated
    history is recomputed under the set up to now, and its recorded history is
    deleted. The narrative and the history then both match the active
    telemetry. A logbook that holds entries ingested from a facility logbook is
    left as it is. The past sessions of the web terminal are replaced with the
    ones the set states; sessions the operators started are kept. Use
    --no-seed-logbook or --no-seed-archiver to leave one store alone, or
    --no-seed to touch no stored data and no past sessions.

    Each simulator instance has an active set of its own, and --target names
    whose is replaced. The stored data follows the va instance: a set applied
    to the stand-in changes its telemetry and nothing stored.
    """
    from osprey.simulation.apply import (
        ApplyIncompleteError,
        apply_scenarios,
        archive_seeded,
        preflight_archive_rewrite,
        require_view_scenarios,
    )
    from osprey.simulation.targets import HISTORY_TARGET
    from osprey_connectors.simulation.state import (
        resolve_active_scenarios,
        scenario_targets,
        validate_composition,
    )

    repo_root, config = _resolve_deployment(repo)
    _require_simulator_view(repo_root)
    target, named, shared = _resolve_sim_target(config, repo_root, target)
    # The stored data follows one instance's set, so a set applied to the
    # other is never seeded, whatever the flags say.
    telemetry_only = target != HISTORY_TARGET
    seed_logbook = not (no_seed or no_seed_logbook or telemetry_only)
    seed_archive = not (no_seed or no_seed_archiver or telemetry_only)
    seed_sessions = not (no_seed or telemetry_only)
    # After the deployment resolves, never before: a naive --now is stamped with
    # the facility timezone, and that zone is only knowable once this repo's
    # render is the config being read.
    now = _parse_now(now_iso) if now_iso else None
    ariel_config = config.get("ariel")

    # Validate pure, write last: every check that can reject the requested set
    # runs here, ahead of the purge prompt and of the first write, so a
    # collision or an aborted prompt leaves the project completely untouched.
    # The set is judged on the build's simulator view, by the rule the serving
    # composite applies, so the command refuses exactly the sets the simulator
    # would refuse to serve.
    try:
        scenarios = require_view_scenarios(repo_root)
        conflicts = validate_composition(
            {name: scenario_targets(scenario) for name, scenario in scenarios.items()},
            resolve_active_scenarios(names),
        )
    except ValueError as exc:
        output.fail("Cannot activate these scenarios", str(exc))
        raise SystemExit(1) from None
    if conflicts:
        output.fail("Cannot activate these scenarios", "; ".join(map(str, conflicts)))
        raise SystemExit(1)

    # The archive rewrite's own refusals belong here too, not inside it: a
    # store whose password the project's .env does not carry, or an event
    # positioned by window fraction, would otherwise be discovered after
    # the scenario is live and the logbook reseeded -- leaving telemetry
    # and narrative saying one thing and the untouched history another.
    store: dict | None = None
    if seed_archive:
        try:
            store = preflight_archive_rewrite(repo_root, config, list(names))
        except (ValueError, RuntimeError) as exc:
            output.fail("The stored archive cannot be rebuilt", str(exc))
            raise SystemExit(1) from None

    if seed_logbook and not yes and ariel_config:
        from osprey.services.ariel_search.cli_operations import (
            get_purge_info,
            ingested_entry_count,
        )

        info: PurgeInfo | None
        try:
            info = asyncio.run(get_purge_info(ariel_config, store_deadline_s=_STORE_DEADLINE_S))
            # A logbook with facility entries is not purged, so there is nothing to confirm.
            if asyncio.run(ingested_entry_count(ariel_config, store_deadline_s=_STORE_DEADLINE_S)):
                info = None
        except Exception:
            info = None  # DB unreachable — apply will surface the error below
        if info is not None:
            output.report(
                f"This will PURGE {info.entry_count} existing logbook "
                f"entr{'y' if info.entry_count == 1 else 'ies'} and reseed from the "
                f"active scenarios."
            )
            click.confirm("Continue?", abort=True)

    # A store no deploy has seeded holds nothing the rebuild would replace (it
    # is skipped), so there is nothing to confirm; one that cannot be read is asked about.
    if seed_archive and not yes and store is not None and archive_seeded(store) is not False:
        _confirm_archive_rewrite(store)

    try:
        result = apply_scenarios(
            repo_root,
            list(names),
            target=target,
            seed_logbook=seed_logbook,
            seed_archive=seed_archive,
            seed_sessions=seed_sessions,
            rebuild=True,
            now=now,
            store_deadline_s=_STORE_DEADLINE_S,
        )
    except ApplyIncompleteError as exc:
        from osprey.services.ariel_search.exceptions import StoreSilentError

        cause = exc.__cause__
        remedy = None
        if isinstance(cause, StoreSilentError) or "connect" in str(cause).lower():
            remedy = "check that the store is running ('osprey up'), or pass --no-seed"
        output.fail("The scenarios were applied in part", str(exc), remedy)
        raise SystemExit(1) from None
    except (ValueError, RuntimeError) as exc:
        output.fail("The scenarios could not be applied", str(exc))
        raise SystemExit(1) from None
    except Exception as exc:
        from osprey.services.ariel_search.exceptions import StoreSilentError

        if isinstance(exc, StoreSilentError):
            output.fail(
                str(exc), None, "check that the ARIEL database is running, or pass --no-seed"
            )
            raise SystemExit(1) from None
        msg = str(exc)
        if "connect" in msg.lower():
            output.fail(
                "Cannot connect to the ARIEL database",
                None,
                "start it with 'osprey up', or pass --no-seed",
            )
            raise SystemExit(1) from None
        raise

    on = f" on {target}" if named else ""
    output.report(f"✓ Active scenarios{on}: " + ", ".join(result.active))
    _report_no_effect(result.no_effect)
    if shared:
        output.note(_SHARED_SET_NOTE)
    if telemetry_only:
        output.note(
            f"(telemetry only: the logbook, the stored archive and the past sessions follow "
            f"{HISTORY_TARGET} and were not touched; --target {HISTORY_TARGET} changes the set "
            f"they follow)"
        )
        return
    if not seed_logbook:
        output.note("(logbook unchanged)")
    elif result.ingested_entries:
        output.note(
            f"(logbook unchanged: it holds {result.ingested_entries:,} entries "
            "ingested from a facility logbook)"
        )
    elif result.logbook_seeded:
        output.report(f"✓ Seeded {result.logbook_seeded} logbook entries (purged and reseeded).")
    elif ariel_config is None:
        output.note("(no ARIEL configured, so the logbook was not seeded)")

    if not seed_archive:
        output.note("(stored archive unchanged)")
    elif result.archiver is not None and not result.archiver.skipped:
        output.report(f"✓ Archive rebuilt: {result.archiver.describe()}")
    elif result.archiver is not None:
        output.note(f"({result.archiver.skipped})")

    if not seed_sessions:
        output.note("(past sessions unchanged)")
    elif result.session_seeds:
        output.report(
            "✓ Past sessions: the web terminal replaces them with the set's at its next "
            "session listing; a session still open goes once nothing holds it"
        )
    else:
        output.note("(past sessions unchanged: no session seed could be written; see the log)")
