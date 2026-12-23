"""Loads plans from a layered directory catalog plus the legacy facility
plan-injection contract, and merges both into one trust-resolved plan set.

Two kinds of plan source, both scanned into the same fail-closed registry:

- **Directory layers** — ordered ``(directory, provenance)`` pairs, each
  scanned for ``.py`` files exposing ``PLAN_METADATA``/``build_plan``
  (optionally ``PARAMS`` and ``render``). Device-agnostic: these files never define
  ``get_devices()``; their plans resolve device names against the bridge's
  own device map at launch.
- **The legacy single-module contract** — a single ``.py`` file exposing
  ``PLANS: dict[str, PlanSpec]`` and ``get_devices()``, resolved from
  ``BLUESKY_PLAN_MODULE`` (env) or ``bluesky.plan_module`` (config.yml). It is
  folded in as a one-entry ``facility``-tier layer — and is the only source of
  injected devices.

Layer sources and their provenance-tier mapping:

1. ``shipped`` — the in-image core dir bundled with this package
   (``plans_core/``, alongside this module). May not exist yet in a given
   install; an absent/empty directory is not an error.
2. ``preset`` — directories listed in ``bluesky.plan_dirs`` in config.yml.
   Config-shipped and versioned with a deployment's config bundle: lower
   operator trust than a per-instance runtime override.
3. ``facility`` — directories listed in ``BLUESKY_PLAN_DIRS`` (env,
   ``os.pathsep``-separated), set per bridge instance at launch. This mirrors
   the legacy contract's own precedent that an env override outranks
   config (``BLUESKY_PLAN_MODULE`` wins over ``bluesky.plan_module``). The
   legacy single-module contract itself is also pinned to ``facility`` —
   it is scanned *first*, so a lower-trust directory layer (``shipped`` or
   ``preset``) can never silently reclaim a name it already owns; only an
   equal- or higher-trust directory layer can.

Trust order (ascending): ``shipped < preset < facility < session <
unreviewed``. A same-name collision across layers is resolved fail-closed:
a strictly-higher-trust incoming plan overrides (warns); a strictly-lower-
trust incoming plan is rejected outright (errors, keeps the existing
registration); an equal-trust collision lets the later-scanned definition win
(warns) — same-tier directories are all operator-controlled, so there is no
principled tie-breaker beyond scan order.

4. ``session`` — the bridge-owned, writable directory resolved by
   ``session_dir.resolve_session_plan_dir()``. Unlike every layer above, this
   one is agent-authored, not operator-supplied — so a ``session`` (or a
   future ``unreviewed``) file is subject to an additional LOAD-TIME gate
   (``_load_plan_file``) before it is ever ``exec_module``'d: its current
   on-disk content is hashed with ``plan_validation.hash_plan_body`` and
   checked against ``validation_record.validation_records`` for a passing
   record. No record, no exec — the file is skipped like any other
   quarantined file, never registered, never launchable. This is the
   feature's primary enforcement point: it runs on every scan (see
   ``get_facility_plans``), so an edit that invalidates a previously-passing
   file's hash re-quarantines it on the very next scan. Higher-trust tiers
   carry no such gate — they are exec'd on discovery unconditionally, as
   they always have been.

Deliberately free of bluesky/ophyd/tiled imports — this module only execs
plan files and reads pydantic metadata; only a loaded module itself needs
bluesky. The bluesky stack is a core dependency now, but keeping this module
import-clean of it still lets `plan_loader.py` be imported in any bridge process
without loading the RunEngine.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from osprey.utils.module_loading import load_by_path

from .figure import REASON_RENDER_NOT_SUPPORTED_FOR_SESSION_PLANS, Figure, RowWindow
from .plan_fields import (
    MOVABLE_ROLE,
    TRIGGERED_ROLE,
    channel_roles,
    check_fixed_fields,
    fixed_fields,
    validate_field_value,
)
from .plan_metadata import PlanMetadata, check_presentation_names, parse_plan_metadata
from .plan_types import PlanSpec, Provenance
from .plan_validation import hash_plan_body
from .session_dir import resolve_session_plan_dir
from .validation_record import validation_records

logger = logging.getLogger("osprey.services.bluesky_bridge.plan_loader")

# Set per bridge instance by the framework server definition (mirrors
# BLUESKY_BRIDGE_URL/BLUESKY_LAUNCH_TOKEN); wins outright over config.yml.
_MODULE_PATH_ENV = "BLUESKY_PLAN_MODULE"

# os.pathsep-separated list of directory-layer dirs, set per bridge instance.
_PLAN_DIRS_ENV = "BLUESKY_PLAN_DIRS"

# os.pathsep-separated list of plan names to exclude from the catalog, set per
# bridge instance. Unioned with config.yml's ``bluesky.excluded_plans``.
_EXCLUDED_PLANS_ENV = "BLUESKY_EXCLUDED_PLANS"

# The in-image core plan directory shipped with this package (scanned even if
# absent/empty).
_SHIPPED_PLANS_DIR = Path(__file__).parent / "plans_core"

# `sys.modules` name prefixes for the by-path loads: one for directory-layer
# plan files, one for the legacy single-module contract.
PLAN_MODULE_PREFIX = "_osprey_bridge_plan_"
LEGACY_MODULE_PREFIX = "_bluesky_bridge_facility_plans_"

_TRUST_ORDER: dict[Provenance, int] = {
    "shipped": 0,
    "preset": 1,
    "facility": 2,
    "session": 3,
    "unreviewed": 4,
}


class _EmptyParams(BaseModel):
    """Default parameter schema for a directory-layer plan file with no ``PARAMS``.

    Phase-2 session plans may not ship a schema; a permissive empty model
    keeps the loader forward-compatible rather than rejecting such a file.
    """


class PlanLoaderError(ValueError):
    """A directory-layer plan file fails its load contract (missing/uncallable
    ``build_plan``, malformed ``PARAMS``, a declared write with no movable
    channel field). Always caught and quarantined by the scanner — never
    escapes this module."""


@dataclass
class FacilityPlans:
    """The bridge's merged plans and devices, aggregated across every layer."""

    plans: dict[str, PlanSpec[Any]] = field(default_factory=dict)
    devices: dict[str, Any] = field(default_factory=dict)


def _resolve_plan_module_path() -> str | None:
    """Resolve the legacy facility plan module's filesystem path.

    Resolution order:

    1. ``BLUESKY_PLAN_MODULE`` env var (a filesystem path) — set by the
       framework server definition per bridge instance; wins outright.
    2. ``bluesky.plan_module`` in config.yml (local/dev convenience).
    3. ``None`` — no legacy facility module is injected.
    """
    path = os.environ.get(_MODULE_PATH_ENV)
    if path:
        return path

    from osprey_connectors.workspace import load_osprey_config

    config = load_osprey_config()
    value = config.get("bluesky", {}).get("plan_module")
    return str(value) if value else None


def _resolve_plan_dir_layers() -> list[tuple[Path, Provenance]]:
    """Ordered ``(directory, provenance)`` layers for the directory scan, ascending trust.

    See the module docstring for the full source-to-tier mapping rationale.
    The ``session`` layer is appended last (highest trust so far — see
    ``_TRUST_ORDER``) and resolves to the bridge-owned, writable directory
    from ``session_dir.resolve_session_plan_dir()``; unlike every layer
    above it, files landing there are gated at load time (see
    ``_load_plan_file``) rather than trusted on discovery.
    """
    layers: list[tuple[Path, Provenance]] = [(_SHIPPED_PLANS_DIR, "shipped")]

    from osprey_connectors.workspace import load_osprey_config

    config = load_osprey_config()
    preset_dirs = config.get("bluesky", {}).get("plan_dirs") or []
    if isinstance(preset_dirs, str):
        preset_dirs = [preset_dirs]
    layers.extend((Path(d), "preset") for d in preset_dirs)

    env_value = os.environ.get(_PLAN_DIRS_ENV)
    if env_value:
        layers.extend((Path(d), "facility") for d in env_value.split(os.pathsep) if d)

    layers.append((resolve_session_plan_dir(), "session"))

    return layers


def _resolve_excluded_plans() -> set[str]:
    """Plan names to exclude from the catalog, unioned across env and config.yml.

    Two sources, both contributing to the returned set:

    1. ``BLUESKY_EXCLUDED_PLANS`` (env, ``os.pathsep``-separated), set per
       bridge instance at launch — mirrors ``BLUESKY_PLAN_DIRS``.
    2. ``bluesky.excluded_plans`` in config.yml, either a ``list[str]`` or a
       bare ``str`` (coerced to a one-element list, mirroring
       ``bluesky.plan_dirs``).

    Empty tokens are skipped from both sources. Pure and deterministic given
    env + config; no side effects.
    """
    excluded: set[str] = set()

    env_value = os.environ.get(_EXCLUDED_PLANS_ENV)
    if env_value:
        excluded.update(t for t in env_value.split(os.pathsep) if t)

    from osprey_connectors.workspace import load_osprey_config

    config = load_osprey_config()
    config_excluded = config.get("bluesky", {}).get("excluded_plans") or []
    if isinstance(config_excluded, str):
        config_excluded = [config_excluded]
    excluded.update(t for t in config_excluded if t)

    return excluded


def _load_module_from_path(path: Path) -> Any:
    """Import the legacy single facility plan module at ``path``, by path.

    A missing file is refused here with the bridge's own message; everything
    else (naming, registration, cleanup on failure) is `load_by_path`.
    """
    if not path.is_file():
        raise FileNotFoundError(f"facility plan module not found: {path}")
    return load_by_path(path, LEGACY_MODULE_PREFIX)


def _load_plan_module_from_path(path: Path) -> Any:
    """Import a directory-layer `.py` file under its path-derived module name.

    Directory layers commonly reuse stems across layers (e.g. a shipped and a
    facility-tier `orm.py`); `load_by_path` names each file after its resolved
    absolute path, so every file keeps a distinct `sys.modules` entry.
    """
    return load_by_path(path, PLAN_MODULE_PREFIX)


def _iter_plan_files(directory: Path) -> Iterator[Path]:
    """Yield a layer directory's plan files, sorted for deterministic scan order.

    Tolerates a missing/non-directory path (not an error — see the module
    docstring). Skips `__init__.py` and any other dunder-named module.
    """
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.py")):
        stem = path.stem
        if stem.startswith("__") and stem.endswith("__"):
            continue
        yield path


def _register_plan(
    registry: dict[str, tuple[Provenance, str, PlanSpec[Any]]],
    name: str,
    provenance: Provenance,
    source: str,
    spec: PlanSpec[Any],
) -> None:
    """Register ``spec`` under ``name``, resolving a same-name collision by trust tier.

    Fail-closed: a lower-trust incoming plan never overrides a higher-trust
    registration — it is rejected outright and the existing registration
    stays. A strictly-higher-trust incoming plan overrides (warns). An
    equal-trust collision lets the later-scanned definition win (warns) —
    same-tier directories are all operator-controlled.
    """
    existing = registry.get(name)
    if existing is None:
        registry[name] = (provenance, source, spec)
        return

    existing_provenance, existing_source, _ = existing
    incoming_rank = _TRUST_ORDER[provenance]
    existing_rank = _TRUST_ORDER[existing_provenance]

    if incoming_rank > existing_rank:
        logger.warning(
            "plan_loader: higher-trust plan %r from %s (%s) overrides lower-trust "
            "registration from %s (%s)",
            name,
            source,
            provenance,
            existing_source,
            existing_provenance,
        )
        registry[name] = (provenance, source, spec)
    elif incoming_rank < existing_rank:
        logger.error(
            "plan_loader: rejecting lower-trust plan %r from %s (%s) — a higher-trust "
            "registration from %s (%s) already owns this name",
            name,
            source,
            provenance,
            existing_source,
            existing_provenance,
        )
    else:
        logger.warning(
            "plan_loader: plan %r redefined at equal trust (%s) — %s overrides %s",
            name,
            provenance,
            source,
            existing_source,
        )
        registry[name] = (provenance, source, spec)


def _resolve_render(
    module: Any,
    path: Path,
    provenance: Provenance,
) -> Callable[[RowWindow, Any], Figure] | None:
    """Resolve a plan file's optional module-level ``render(window, params)``.

    Never raises, and never causes a quarantine: a plan whose ``render`` is
    unusable is still a perfectly good plan to *launch*, and refusing to
    register it would take the scan away over a drawing concern. The worst
    outcome here is ``None``, which the figure route serves as the default
    figure with a reason attached.

    The rule, by tier:

    - ``session``/``unreviewed`` — never resolved, even when the file defines
      one. ``render()`` runs in the bridge API process on every poll tick of
      every watching client, so an agent-authored one is an unbounded-work
      denial-of-service seam that the validation gate (which checks the file
      is a *plan*, not that its drawing code terminates) does not close. A
      file that declares one warns at load time, quoting the route's
      ``render_not_supported_for_session_plans`` reason so the author sees the
      same words the panel will show them. A file that declares none is
      silent — there is nothing to warn about.
    - ``shipped``/``preset``/``facility`` — a callable module-level ``render``
      is stored on the spec. A *missing* one is silent and ordinary (most
      plans have no view of their own). A present-but-non-callable one warns:
      it reads as an author mistake — a stray constant, or a name shadowed by
      an import — not as a deliberate opt-out.

    ``getattr`` itself is guarded because a module can define ``__getattr__``
    (PEP 562) and raise from it; that must not become a quarantine either.
    """
    try:
        render = getattr(module, "render", None)
    except Exception as exc:  # PEP 562 module __getattr__ may raise
        logger.warning(
            "plan_loader: could not read render from %s (%s): %s — loading without a figure",
            path,
            provenance,
            exc,
        )
        return None

    if provenance in ("session", "unreviewed"):
        if render is not None:
            logger.warning(
                "plan_loader: ignoring render() in %s-tier plan file %s (%s) — a "
                "plan's render() runs in the bridge process on every poll tick, so "
                "it is only honored for operator-supplied plans; this run will show "
                "the default figure",
                provenance,
                path,
                REASON_RENDER_NOT_SUPPORTED_FOR_SESSION_PLANS,
            )
        return None

    if render is None:
        return None
    if not callable(render):
        logger.warning(
            "plan_loader: ignoring non-callable render in %s (%s): %r — loading without a figure",
            path,
            provenance,
            render,
        )
        return None

    return render  # type: ignore[no-any-return]


def _load_plan_file(
    path: Path,
    provenance: Provenance,
    registry: dict[str, tuple[Provenance, str, PlanSpec[Any]]],
) -> None:
    """Load, validate, and register one directory-layer plan file.

    Never raises: any failure (syntax error, missing/invalid `PLAN_METADATA`,
    missing `build_plan`, malformed `PARAMS`, an undeclared write — see the load
    gate below) is logged as a warning and the file is quarantined — skipped,
    without aborting the rest of the scan.

    Catches `SystemExit` alongside `Exception` (it isn't an `Exception`
    subclass) so a plan file that calls `sys.exit()` at import time is
    quarantined like any other bad file rather than aborting the whole
    directory scan — today's shipped/preset/facility tiers are all
    operator-trusted, but this same scan path is where the untrusted
    `session`/`unreviewed` tier lands, where one authored `sys.exit()`
    would otherwise be a sibling-plan discovery denial-of-service. Deliberately
    NOT widened to bare `BaseException`: a genuine `KeyboardInterrupt` or
    `GeneratorExit` must still propagate — an operator's Ctrl-C is not a
    plan-file failure.

    For `provenance in ("session", "unreviewed")` only, a LOAD-TIME gate runs
    first: the file's current content is hashed with
    `plan_validation.hash_plan_body` and checked against
    `validation_record.validation_records` for a passing record. No record,
    no `exec_module` — the file is skipped exactly like a quarantined file
    (never registered, never launchable). Higher-trust tiers (`shipped`,
    `preset`, `facility`) carry no such gate; they are `exec_module`'d on
    discovery unconditionally, as they always have been. Gating strictly on
    provenance (not on "no metadata"/"no record" alone) matters: built-ins and
    the shipped exemplars carry no validation record either, and a broader
    gate would wrongly quarantine them too.

    Every tier passes one further contract check, the LOAD GATE: a plan whose
    metadata declares ``writes: true`` must name at least one movable or
    triggered channel field in its ``PARAMS`` (read via
    `plan_fields.channel_roles`). A plan that claims to change machine state
    without declaring what it moves or triggers is unenforceable downstream —
    the enqueue pre-check, the pre-flight preview and the permission entries
    all describe a write in terms of those declared fields, and with none of
    them there is nothing to check, show, or arm.
    Catching it at load time makes it an authoring error the author sees once,
    rather than a silently under-described write at every launch. A triggered
    field under ``writes: false`` is refused too: triggering a device writes to
    it, so that plan's declaration contradicts itself. A movable field under
    ``writes: false`` is deliberately NOT gated: that direction fails safe, and
    a plan may legitimately take a channel name it only reads back. Plans are
    stored with their introspected roles on `PlanSpec.roles`, so no
    request-time consumer re-walks the schema. The
    same gate holds every default of ``PARAMS`` -- written or made by a
    factory -- to its field's own rule, like a typed value
    (`_check_defaults`): a plan whose own default breaks its own bounds is
    refused here rather than run with a value no operator could have typed. The
    gate holds a fixed channel field (`plan_fields.fixed`) to what the mark
    can be held for, and refuses a layout that places one (`_check_fixed`). The
    gate also holds the metadata's presentation keys to the plan's own
    parameters (`check_presentation_names`): a layout naming a field
    ``PARAMS`` lacks is an authoring error, not a row the form drops.

    An optional module-level ``render`` is resolved onto the spec by
    `_resolve_render`, which is total: no ``render`` attribute, an unusable
    one, or an untrusted tier all yield ``render=None``, and the plan itself
    still registers.
    """
    try:
        if provenance in ("session", "unreviewed"):
            content = path.read_text(encoding="utf-8")
            content_hash = hash_plan_body(content)
            if not validation_records.has_passing_record(content_hash):
                logger.info(
                    "plan_loader: skipping unvalidated %s-tier plan file %s "
                    "(content hash %s has no passing validation record)",
                    provenance,
                    path,
                    content_hash,
                )
                return
        module = _load_plan_module_from_path(path)
        meta = parse_plan_metadata(module, source=str(path))
        build_plan = getattr(module, "build_plan", None)
        if not callable(build_plan):
            raise PlanLoaderError(f"{path}: missing required build_plan callable")
        params_attr = getattr(module, "PARAMS", None)
        if params_attr is None:
            params_schema: type[BaseModel] = _EmptyParams
        elif isinstance(params_attr, type) and issubclass(params_attr, BaseModel):
            params_schema = params_attr
        else:
            raise PlanLoaderError(
                f"{path}: PARAMS must be a pydantic BaseModel subclass, got {params_attr!r}"
            )
        check_presentation_names(meta, params_schema.model_fields, source=str(path))
        roles = tuple(channel_roles(params_schema))
        declared_roles = {role for _, role in roles}
        if meta.writes and not declared_roles & {MOVABLE_ROLE, TRIGGERED_ROLE}:
            raise PlanLoaderError(
                f"{path}: PLAN_METADATA declares writes: true but no movable or triggered "
                f"channel field in PARAMS — a plan that changes machine state must declare "
                f"which channels it moves or triggers"
            )
        if not meta.writes and TRIGGERED_ROLE in declared_roles:
            raise PlanLoaderError(
                f"{path}: PLAN_METADATA declares writes: false but PARAMS has a triggered "
                f"channel field — triggering a device writes to it"
            )
        _check_defaults(path, params_schema)
        _check_fixed(path, meta, params_schema)
        spec = PlanSpec(
            name=meta.name,
            plan=build_plan,
            schema=params_schema,
            description=meta.description,
            metadata=meta,
            provenance=provenance,
            render=_resolve_render(module, path, provenance),
            roles=roles,
        )
    except (Exception, SystemExit) as exc:
        logger.warning("plan_loader: quarantining %s (%s): %s", path, provenance, exc)
        return
    _register_plan(registry, meta.name, provenance, str(path), spec)


def _check_fixed(path: Path, meta: PlanMetadata, params_schema: type[BaseModel]) -> None:
    """Refuse a plan whose fixed fields the mark cannot hold for, or whose layout places one.

    The first is `plan_fields.check_fixed_fields`. The second: a fixed field
    draws no control, so a layout row naming it places nothing.
    """
    try:
        check_fixed_fields(params_schema)
    except ValueError as exc:
        raise PlanLoaderError(f"{path}: {exc}") from exc
    placed = {name for row in meta.layout or () for name in row}
    fixed_placed = sorted(placed.intersection(fixed_fields(params_schema)))
    if fixed_placed:
        raise PlanLoaderError(
            f"{path}: PLAN_METADATA layout names fixed parameter(s): {', '.join(fixed_placed)}"
        )


def _check_defaults(path: Path, params_schema: type[BaseModel]) -> None:
    """Refuse *params_schema* if any top-level default fails its own field.

    Every non-required field's default -- a written one, or the value its
    zero-argument factory makes -- passes `plan_fields.validate_field_value`,
    the same judge a typed value passes. A factory that takes the validated
    data has no value of its own to judge and is skipped. A factory that
    raises is the same refusal, carrying the exception text.
    """
    for name, info in params_schema.model_fields.items():
        if info.is_required() or info.default_factory_takes_validated_data:
            continue
        try:
            default = info.get_default(call_default_factory=True)
            validate_field_value(params_schema, name, default)
        except ValidationError as exc:
            reason = exc.errors()[0]["msg"]
        except Exception as exc:
            reason = str(exc) or type(exc).__name__
        else:
            continue
        raise PlanLoaderError(
            f"{path}: default of PARAMS field {name!r} fails the field's own validation: {reason}"
        )


def load_facility_plans(module_path: str | None = None) -> FacilityPlans:
    """Load the legacy facility ``PLANS``/``get_devices()`` from a config-pointed module path.

    ``module_path`` overrides resolution (mainly for tests); production
    callers leave it unset so it's resolved via env/config.yml (see
    ``_resolve_plan_module_path``). Returns an empty `FacilityPlans` when no
    path is configured — no legacy plans/devices are injected.

    A path that *is* configured but names a missing, unloadable module, or one
    missing the ``PLANS``/``get_devices`` contract, raises rather than
    silently falling back — a misconfigured facility injection should fail
    loudly, not masquerade as "no facility plans".

    Every returned plan's ``provenance`` is normalized to ``"facility"``
    regardless of what the module itself set (or left at its `PlanSpec`
    default) — provenance is loader-assigned, never self-declared.
    """
    path_str = module_path if module_path is not None else _resolve_plan_module_path()
    if not path_str:
        return FacilityPlans()

    module = _load_module_from_path(Path(path_str))

    plans = getattr(module, "PLANS", None)
    if plans is None:
        raise AttributeError(f"facility plan module {path_str!r} does not define PLANS")
    get_devices = getattr(module, "get_devices", None)
    if get_devices is None:
        raise AttributeError(f"facility plan module {path_str!r} does not define get_devices()")

    devices = get_devices()
    logger.info(
        "plan_loader: loaded %d facility plan(s) and %d device(s) from %s",
        len(plans),
        len(devices),
        path_str,
    )

    normalized_plans = {
        name: (spec if spec.provenance == "facility" else replace(spec, provenance="facility"))
        for name, spec in plans.items()
    }
    return FacilityPlans(plans=normalized_plans, devices=dict(devices))


@dataclass
class _StartupLayers:
    """The registry and devices built from every *startup* layer: the legacy
    single-module contract plus the `shipped`/`preset`/`facility` directory
    layers. Cached once per process (see `_startup_layers`) since device
    construction may be expensive (e.g. real EPICS connections) — unlike the
    `session` layer, these are all operator-supplied and don't change without
    a bridge restart, so there is no correctness reason to re-scan them."""

    registry: dict[str, tuple[Provenance, str, PlanSpec[Any]]] = field(default_factory=dict)
    devices: dict[str, Any] = field(default_factory=dict)


def _load_startup_layers(module_path: str | None) -> _StartupLayers:
    """Merge the legacy single-module contract with every startup directory layer.

    The legacy module (if configured) is registered *first*, as a one-entry
    ``facility``-tier layer — so a lower-trust directory layer (``shipped``,
    ``preset``) can never silently reclaim a name it already owns; only an
    equal- or higher-trust directory layer can (see `_register_plan`).
    Directory layers are then scanned in ascending trust order, *excluding*
    the ``session`` layer — that one is deliberately left out of this
    cached, once-per-process build and re-scanned fresh on every
    `get_facility_plans()` call instead (see `_session_layer_signature`).
    Devices come only from the legacy module's `get_devices()` — directory
    layers are device-agnostic.
    """
    registry: dict[str, tuple[Provenance, str, PlanSpec[Any]]] = {}

    legacy = load_facility_plans(module_path)
    legacy_source = module_path or _resolve_plan_module_path() or "<unconfigured>"
    for name, spec in legacy.plans.items():
        _register_plan(registry, name, "facility", str(legacy_source), spec)

    for directory, provenance in _resolve_plan_dir_layers():
        if provenance == "session":
            continue
        for path in _iter_plan_files(directory):
            _load_plan_file(path, provenance, registry)

    return _StartupLayers(registry=registry, devices=dict(legacy.devices))


# ---------------------------------------------------------------------------
# Module-level caches. `_startup_layers` is built once per process (see
# `_StartupLayers`) — the expensive part (e.g. real device construction).
# `_merged_plans` caches only the *previous return value*: every call still
# re-scans and re-gates the session layer from scratch (see
# `get_facility_plans`), but when that fresh scan produces a result equal to
# what was last returned (the common case — an unauthored or unchanged
# session directory), the old object is handed back instead of a new one, so
# repeat callers that compare by identity (or just want a stable reference)
# see one. A signature/mtime-based skip was deliberately rejected: a file's
# mtime doesn't change when a *validation record* is added after the fact
# (the validate route only touches `validation_record.py`, never the
# file), so caching on file staleness alone would keep serving a stale
# rejection after a plan actually became valid — exactly the live-authoring
# case this layer exists for. Re-gating on every call is the correctness
# requirement; the equality check below is purely a reference-stability nicety.
# ---------------------------------------------------------------------------
_startup_layers: _StartupLayers | None = None
_merged_plans: FacilityPlans | None = None
# Warn-once guard for excluded names that match no registered plan. Keyed on
# ``(frozenset(unmatched), frozenset(registry.keys()))`` so a stable
# misconfiguration warns exactly once, re-warning only when the unmatched set or
# the live registry keys actually change (e.g. a new session plan appears).
_warned_exclusions: tuple[frozenset[str], frozenset[str]] | None = None


def get_facility_plans() -> FacilityPlans:
    """The bridge process's merged plans/devices.

    Aggregates the legacy single-module contract with every directory layer
    (`shipped`/`preset`/`facility`/`session`) into one trust-resolved plan
    set. The startup layers are loaded once and cached (see
    `_load_startup_layers`) — but the `session` layer is a live authoring
    surface (`POST /plans/session` writes into it between
    requests, and its validation status can change without the file itself
    changing), so it is fully re-scanned and re-gated (see `_load_plan_file`)
    on *every* call, merged fresh over the cached startup registry. A newly
    written and validated session plan therefore appears on the very next
    call, with no bridge restart and no explicit cache invalidation.
    """
    global _startup_layers, _merged_plans, _warned_exclusions

    if _startup_layers is None:
        _startup_layers = _load_startup_layers(None)

    registry = dict(_startup_layers.registry)
    for path in _iter_plan_files(resolve_session_plan_dir()):
        _load_plan_file(path, "session", registry)

    plans = {name: spec for name, (_, _, spec) in registry.items()}

    # Drop excluded plans BEFORE wrapping/caching: filtering after the
    # `_merged_plans` equality compare below would cache and return an
    # UNFILTERED result. An excluded name that matches no registered plan warns
    # exactly once (guarded on the unmatched set + live registry keys), so a
    # stable misconfiguration doesn't warn on every scan.
    excluded = _resolve_excluded_plans()
    unmatched = excluded - set(registry.keys())
    if unmatched:
        key = (frozenset(unmatched), frozenset(registry.keys()))
        if key != _warned_exclusions:
            logger.warning(
                "plan_loader: excluded plan name(s) %s matched no registered plan",
                sorted(unmatched),
            )
            _warned_exclusions = key
    for name in excluded:
        plans.pop(name, None)

    merged = FacilityPlans(plans=plans, devices=dict(_startup_layers.devices))

    if _merged_plans is not None and merged == _merged_plans:
        return _merged_plans
    _merged_plans = merged
    return _merged_plans


def reset_facility_plans() -> None:
    """Clear every cached layer (startup and last-merged result) — for testing."""
    global _startup_layers, _merged_plans, _warned_exclusions
    _startup_layers = None
    _merged_plans = None
    _warned_exclusions = None
