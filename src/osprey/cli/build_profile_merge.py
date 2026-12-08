"""Profile inheritance merging and content hashing.

Resolves the ``extends`` chain into a single raw YAML dict — deep-merging each
layer, applying ``exclude:`` list subtraction, and detecting circular
references — and derives the canonical content hashes stamped into build
manifests. Hashing lives here rather than beside preset discovery because it
hashes the *resolved* profile, which requires ``extends`` resolution; keeping it
here leaves :mod:`osprey.cli.build_profile_presets` a leaf.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from osprey.utils.workspace import (
    APPS_DIRNAME,
    LAYER_DIR_KINDS,
    PROFILE_FILENAME,
    RETIRED_LAYER_DIRS,
    TIERS_DIRNAME,
    USERS_DIRNAME,
)
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import (
    configured_targets,
    resolve_target,
    tier_allows,
    tier_writes,
)

from . import build_profile_document as _document
from .build_profile_document import RENDER_KEYS, _read_profile_document, retired_write_origin
from .build_profile_presets import (
    PRESET_ONLY_KEYS,
    _load_preset_raw,
    _preset_exists,
    is_bundled_preset_dir,
    list_presets,
    resolve_service_template,
    resolve_triggers_path,
)
from .build_sources import ConfigProvenance, ProfileLayer, config_leaves
from .derived_keys import derived_key_errors
from .profile_root import ProfileKind, resolve_profile_root, symlink_escapes

if TYPE_CHECKING:
    from .build_profile_load import PersonDocument

_LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Profile inheritance helpers
# ---------------------------------------------------------------------------


def _merge_lists(base: list, child: list) -> list:
    """Merge two YAML lists.

    String lists: union with dedup, base order preserved.
    Other lists (e.g. lifecycle step dicts): concatenate.
    """
    if not base and not child:
        return []
    all_items = base + child
    if all(isinstance(x, str) for x in all_items):
        seen: set[str] = set()
        merged: list[str] = []
        for item in all_items:
            if item not in seen:
                seen.add(item)
                merged.append(item)
        return merged
    return list(base) + list(child)


def _deep_merge(base: dict, child: dict) -> dict:
    """Deep-merge two raw YAML profile dicts (child wins on conflict)."""
    merged = dict(base)
    for key, child_val in child.items():
        if key not in base:
            merged[key] = child_val
        else:
            base_val = base[key]
            if isinstance(base_val, dict) and isinstance(child_val, dict):
                merged[key] = _deep_merge(base_val, child_val)
            elif isinstance(base_val, list) and isinstance(child_val, list):
                merged[key] = _merge_lists(base_val, child_val)
            else:
                merged[key] = child_val
    return merged


# String-list profile fields that ``exclude:`` may subtract from. Deliberately
# excludes ``config`` — list subtraction only makes sense for the plain string
# collections a child inherits via ``extends``, not for a mapping whose entries
# are key/value settings rather than names. The dict-shaped convention fields
# (``mcp_servers``, ``services``) are reachable through ``exclude:`` by a
# different route: _apply_exclude drops the named declaration alongside the
# files, which is why they are absent here rather than unreachable.
_EXCLUDABLE_FIELDS: frozenset[str] = frozenset(
    {
        "skills",
        "rules",
        "hooks",
        "agents",
        "output_styles",
        "web_panels",
        "dependencies",
    }
)


def _convention_key_for_field(field_name: str) -> str | None:
    """The key of the convention, if any, an ``exclude:`` field names.

    Args:
        field_name: One key of an ``exclude:`` mapping.

    Returns:
        The matching convention key
        (:data:`~osprey.cli.profile_conventions.CONVENTION_SOURCES`), or ``None``
        when the field names no convention. A profile spells its list fields
        with underscores (``output_styles``) while the key is hyphenated
        (``output-styles``), so an underscore fallback bridges the two; the
        identity match runs first, which keeps ``mcp_servers`` — whose key
        really does carry an underscore — from being rewritten.
    """
    from .profile_conventions import CONVENTION_SOURCES

    if field_name in CONVENTION_SOURCES:
        return field_name
    hyphenated = field_name.replace("_", "-")
    return hyphenated if hyphenated in CONVENTION_SOURCES else None


# ``exclude:`` fields whose entries name built-in library artifacts rather than
# profile-authored files. A bare name in one of these profile lists must be one
# the built-in library carries (``validate_artifacts``); the profile's own
# ``agents/orbit-writer.md`` is selected by its directory-prefixed spelling,
# ``agents/orbit-writer``, in the same list. The two namespaces are disjoint,
# which is why the two ``exclude:`` spellings below have to mean different
# things.
#
# ``hooks`` is the one field whose two namespaces cannot collide by accident:
# the library selects a hook by a readable short name (``writes-check``) while
# a profile-shipped one is named by the filename the render wires into
# ``settings.json`` (``hooks/osprey_writes_check.py``). The library probe below
# still decides, as it does for every other field — the two spellings simply
# cannot be confused for one another the way ``rules/safety`` and ``safety``
# can.
_ARTIFACT_LIBRARY_FIELDS: frozenset[str] = frozenset(
    {"hooks", "rules", "skills", "agents", "output_styles"}
)


def _selecting_list_field(key: str | None) -> str | None:
    """The profile list field that selects the convention *key*, if any."""
    from .profile_conventions import SELECTED_CONVENTION_SOURCES

    return next(
        (field for field, convention in SELECTED_CONVENTION_SOURCES.items() if convention == key),
        None,
    )


def _is_library_selection(field_name: str, name: str) -> bool:
    """Whether ``name`` under ``field_name`` names a built-in library artifact.

    Args:
        field_name: The ``exclude:`` key the entry was listed under.
        name: The bare entry.

    Returns:
        ``True`` only for a field the built-in library governs whose entry that
        library actually carries. An unreadable library answers ``False``: the
        exclusion still applies, it is merely also recorded as a file omission,
        which is the harmless direction to be wrong in.
    """
    if field_name not in _ARTIFACT_LIBRARY_FIELDS:
        return False
    from .templates.artifact_library import list_artifacts

    try:
        return name in set(list_artifacts(field_name))
    except Exception:
        return False


def _split_exclude_entry(field_name: str, key: str | None, entry: Any) -> tuple[str, bool]:
    """Split one ``exclude:`` entry into its bare name and its spelling.

    The spelling is the contract, because the two things a profile can select
    by name live in disjoint namespaces. ``channel-finder`` is a built-in
    library artifact the profile *selects*; ``agents/channel-finder`` is a file
    the profile *ships*, which shadows the built-in one. Excluding the shadow
    must leave the selection standing — that is what makes the built-in version
    render again — so the two spellings cannot be treated as equivalent.

    Args:
        field_name: The ``exclude:`` key the entry was listed under.
        key: The key of that field's convention, or ``None``.
        entry: The raw list entry.

    Returns:
        ``(name, qualified)`` — the bare name, and whether it was written with
        its convention directory as a prefix.

    Raises:
        BuildProfileError: If the entry is not a string, is qualified with a
            *different* convention directory than the key it sits under, or is
            a prefix naming nothing. Each of those would otherwise exclude the
            wrong artifact, or nothing at all, while looking like it worked.
    """
    if not isinstance(entry, str):
        raise BuildProfileError(
            f"exclude.{field_name}: entries must be strings naming one artifact "
            f"(got {type(entry).__name__}: {entry!r})"
        )
    head, sep, tail = entry.partition("/")
    if not sep:
        return entry, False
    if key is not None and head in (key, field_name):
        if not tail:
            raise BuildProfileError(
                f"exclude.{field_name}: entry {entry!r} names no artifact after the "
                f"{head + '/'!r} prefix."
            )
        return tail, True
    # Checked for every field, not only convention-backed ones: a qualified
    # entry under an unrelated key (``hooks: [agents/x]``) is the same mistake
    # and must not pass as a literal hook name that matches nothing.
    if _convention_key_for_field(head) is not None:
        raise BuildProfileError(
            f"exclude.{field_name}: entry {entry!r} names a {head!r} artifact under "
            f"the {field_name!r} key. List it under {head!r} instead, or drop the "
            f"{head + '/'!r} prefix if you did mean a {field_name!r} entry."
        )
    return entry, False


def _apply_config_exclude(merged: dict[str, Any], entries: Any) -> None:
    """Subtract ``exclude.config`` entries from list-valued ``config:`` keys.

    Each key names a ``config:`` entry by its dotted spelling and maps to the
    items to remove from the list held there. A key the merged config does not
    carry is a silent no-op, like any other absent exclusion; a key that is
    present but holds something other than a list is refused, because the
    profile would then be making two statements about one fact.

    Args:
        merged: The merged raw profile dict (mutated in place).
        entries: The raw ``exclude.config`` value.

    Raises:
        BuildProfileError: If ``entries`` is not a mapping, maps a key to a
            non-list, or names a key whose inherited value is not a list.
    """
    if not isinstance(entries, dict):
        raise BuildProfileError(
            "exclude.config must be a mapping of dotted config key to the list of "
            f"entries to remove (got {type(entries).__name__})"
        )
    config = merged.get("config")
    for key, removal in entries.items():
        if not isinstance(removal, list):
            raise BuildProfileError(
                f"exclude.config.{key} must be a list of entries to remove "
                f"(got {type(removal).__name__})"
            )
        if not isinstance(config, dict) or key not in config:
            continue
        current = config[key]
        if not isinstance(current, list):
            raise BuildProfileError(
                f"exclude.config.{key}: the inherited value is not a list "
                f"(got {type(current).__name__}). exclude: takes entries out of a "
                "list; to change a scalar, state it under config: instead."
            )
        config[key] = [item for item in current if item not in removal]


def _refuse_excluded_helpers(names: Iterable[str]) -> None:
    """Refuse a bare helper under ``exclude: hooks:``.

    A helper is never selected, so there is nothing to subtract: it ships with
    the hooks that need it. A profile's own copy is omitted by its qualified
    spelling (``hooks/<name>``), which this leaves alone.

    Raises:
        BuildProfileError: Naming the first helper among *names*.
    """
    from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog
    from osprey.cli.templates.artifact_library import helper_refusal

    helpers = BuildArtifactCatalog.default().helpers()
    for name in names:
        if f"hooks/{name}" in helpers:
            raise BuildProfileError(helper_refusal(f"hooks/{name}"))


def _apply_exclude(
    merged: dict[str, Any],
    exclude: Any,
    *,
    artifacts: set[str] | None = None,
    shadow_candidates: set[str] | None = None,
) -> None:
    """Subtract ``exclude`` entries from ``merged`` in place, recording artifacts.

    ``exclude`` is a mapping of field name to a list of entries to remove, and
    the SPELLING of each entry decides which of the two things it removes:

    * bare (``channel-finder``) subtracts from the string list
      (:data:`_EXCLUDABLE_FIELDS`), so a built-in artifact an ``extends`` base
      selected is no longer selected;
    * qualified (``agents/channel-finder``) records the entry in ``artifacts``
      as ``"<key>/<name>"`` so the build omits the profile's own file for
      it, and drops that same qualified selection from the list, leaving the
      bare library selection alone.

    Keeping them apart is what makes FR-10's promise true: a profile that ships
    ``agents/channel-finder.md`` shadows the built-in agent of that name, and
    excluding the shadow by its qualified spelling drops only the file, so the
    still-selected built-in version renders again. Conflating the two would
    delete both and the artifact would vanish entirely.

    A bare entry that the built-in library does *not* carry is recorded as a
    file omission too — it cannot be a library selection (``validate_artifacts``
    would reject it), so the only thing it can mean is the profile's own file.
    Dict-shaped fields (``mcp_servers``, ``services``) drop the declaration on
    either spelling: the declaration names the profile's own directory, so
    omitting the files while leaving it standing would deploy a server whose
    source is missing, and there is no built-in version to fall back to.

    ``config`` is the one key whose value is a mapping rather than a list: each
    entry names a list-valued ``config:`` key by its dotted spelling and lists
    the items to subtract from it (``exclude: {config: {deployed_services:
    [mongodb]}}``). That is how a layer — a host-variant overlay above all —
    deploys fewer services than the profile it sits on: the inheritance merge
    unions lists, so a layer cannot state a shorter one, and taking away has
    to be said. See :func:`_apply_config_exclude`.

    Excluding an entry that is not present is a silent no-op. Because this runs
    after each ``_deep_merge`` in :func:`_resolve_extends`, a deeper ``extends``
    layer that re-adds an entry merges in afterwards and wins; an entry re-added
    by an override file or ``--set`` merges *before* extends resolution and is
    stripped again here, so it cannot win.

    Args:
        merged: The merged raw profile dict (mutated in place).
        exclude: The raw ``exclude`` value from a profile layer.
        artifacts: Set collecting convention-artifact exclusions, mutated in
            place. ``None`` skips recording, for callers that only need list
            subtraction.
        shadow_candidates: Set collecting the *other* half — bare entries that
            named a built-in library artifact, as ``"<key>/<name>"`` — so a
            caller that knows the profile root can tell whether the profile also
            shadows that name (see :func:`_warn_shadowed_bare_exclusions`).
            Deliberately disjoint from ``artifacts``: these entries record no
            file omission, which is exactly why they need a separate diagnostic.

    Raises:
        BuildProfileError: If ``exclude`` is not a mapping, names a field that
            is neither an excludable list nor a convention directory, or maps a
            field to a non-list value.
    """
    from .profile_conventions import CONVENTION_SOURCES

    if not isinstance(exclude, dict):
        raise BuildProfileError(
            f"Profile 'exclude' must be a mapping of field name to list "
            f"(got {type(exclude).__name__})"
        )
    for field_name, entries in exclude.items():
        if field_name == "config":
            _apply_config_exclude(merged, entries)
            continue
        key = _convention_key_for_field(field_name)
        if field_name not in _EXCLUDABLE_FIELDS and key is None:
            raise BuildProfileError(
                f"exclude: unknown or non-list field {field_name!r} (must be one of "
                f"{sorted(_EXCLUDABLE_FIELDS)}, a convention directory: "
                f"{sorted(CONVENTION_SOURCES)}, or 'config' mapping a dotted key to "
                "the entries to remove from its list)"
            )
        if not isinstance(entries, list):
            raise BuildProfileError(
                f"exclude.{field_name} must be a list of entries to remove "
                f"(got {type(entries).__name__})"
            )
        split = [_split_exclude_entry(field_name, key, entry) for entry in entries]
        if field_name == "hooks":
            _refuse_excluded_helpers(name for name, qualified in split if not qualified)
        if key is not None:
            for name, qualified in split:
                # One library probe per entry: list_artifacts() walks a
                # directory, and both records below key off the same answer.
                library = not qualified and _is_library_selection(field_name, name)
                if artifacts is not None and not library:
                    artifacts.add(f"{key}/{name}")
                if shadow_candidates is not None and library:
                    shadow_candidates.add(f"{key}/{name}")

        current = merged.get(field_name)
        if isinstance(current, dict):
            for name, _qualified in split:
                current.pop(name, None)
        elif isinstance(current, list):
            removal = {name for name, qualified in split if not qualified}
            merged[field_name] = [item for item in current if item not in removal]
        # A qualified entry also takes the profile's own artifact out of the
        # list that selects it (`exclude: {skills: [skills/beam-check]}` drops
        # `skills/beam-check` from `skills:`), whichever spelling the key used.
        list_field = _selecting_list_field(key)
        selecting = merged.get(list_field) if list_field else None
        if list_field is not None and isinstance(selecting, list):
            qualified_removal = {f"{key}/{name}" for name, qualified in split if qualified}
            merged[list_field] = [item for item in selecting if item not in qualified_removal]


def _apply_exclude_recorded(
    merged: dict[str, Any],
    exclude: Any,
    *,
    artifacts: set[str] | None,
    shadow_candidates: set[str] | None,
    provenance: ConfigProvenance | None,
    layers: Sequence[ProfileLayer],
) -> None:
    """:func:`_apply_exclude`, recording with *provenance* the *layers* that took entries out."""
    before = None if provenance is None else provenance.snapshot(merged)
    _apply_exclude(merged, exclude, artifacts=artifacts, shadow_candidates=shadow_candidates)
    if provenance is not None and before is not None:
        provenance.exclusion(before, merged, layers)


def _resolve_extends(
    raw: dict[str, Any],
    profile_path: Path,
    chain: list[Path] | None = None,
    *,
    artifacts: set[str] | None = None,
    shadow_candidates: set[str] | None = None,
    preset_lineage: list[str] | None = None,
    local_bases: list[Path] | None = None,
    provenance: ConfigProvenance | None = None,
    provenance_layers: Sequence[ProfileLayer] | None = None,
) -> dict[str, Any]:
    """Resolve ``extends`` chain, returning a fully merged raw YAML dict.

    Args:
        raw: The raw YAML dict from the current file.
        profile_path: Resolved path to the current YAML file.
        chain: Paths already visited (for circular-reference detection).
        artifacts: Set collecting convention-artifact exclusions from every
            layer in the chain, mutated in place. ``None`` skips recording.
        shadow_candidates: Set collecting bare library-selection exclusions from
            every layer, mutated in place. ``None`` skips recording.
        preset_lineage: List collecting the bundled presets the chain extends,
            nearest layer first, mutated in place. ``None`` skips recording.
        local_bases: List collecting the non-preset files the chain extends,
            nearest layer first, mutated in place. ``None`` skips recording.
        provenance: Accumulator recording where each ``config:`` leaf and
            top-level field of the result came from. ``None`` skips recording.
        provenance_layers: The documents *raw* was merged from, in merge
            order, when it is more than the file at *profile_path* (a root
            with its host-variant overlays laid over it, or a bundled preset).
            Read only with *provenance*.

    Returns:
        Merged raw dict with ``extends`` consumed.

    Raises:
        BuildProfileError: On missing base, circular reference, or bad YAML.
    """
    if chain is None:
        chain = []

    resolved = profile_path.resolve()
    if resolved in chain:
        cycle = " -> ".join(str(p) for p in chain) + f" -> {resolved}"
        raise BuildProfileError(f"Circular extends detected: {cycle}")
    chain.append(resolved)

    layers: Sequence[ProfileLayer] = ()
    if provenance is not None:
        layers = (
            provenance_layers
            if provenance_layers is not None
            else (ProfileLayer(raw, path=profile_path),)
        )

    extends_value = raw.pop("extends", None)
    if extends_value is None:
        if provenance is not None:
            provenance.merge(None, raw, layers)
        # No base to subtract from — ``exclude`` here can only touch this file's
        # own declarations, which is an author mistake. Apply-to-self (a no-op in
        # practice) and log so it's discoverable, matching the recursive path's
        # "pop exclude before returning" contract.
        exclude_value = raw.pop("exclude", None)
        if exclude_value is not None:
            _LOGGER.debug(
                "Profile %s declares 'exclude' without 'extends'; it can only "
                "affect its own declarations (no inherited entries to remove).",
                resolved,
            )
            _apply_exclude_recorded(
                raw,
                exclude_value,
                artifacts=artifacts,
                shadow_candidates=shadow_candidates,
                provenance=provenance,
                layers=layers,
            )
        return raw

    # Try a bundled preset by name first; fall through to filesystem-path
    # resolution. Path-shaped values like ``site-base.yml`` correctly miss the
    # preset probe (it looks up ``site-base.yml.yml``) and resolve as paths, so
    # a profile that extends a sibling file keeps those semantics.
    preset_path = _preset_exists(extends_value)
    if preset_path is not None:
        base_path = preset_path
    else:
        base_path = (profile_path.parent / extends_value).resolve()
        if not base_path.exists():
            available = ", ".join(list_presets()) or "(none)"
            raise BuildProfileError(
                f"Cannot resolve extends: {extends_value!r}. "
                f"No bundled preset by that name (available: {available}), "
                f"and no file at {base_path}."
            )
        if local_bases is not None:
            local_bases.append(base_path)

    base_raw = _read_profile_document(base_path)

    if not isinstance(base_raw, dict):
        raise BuildProfileError(f"Extended profile must be a YAML mapping: {base_path}")

    if preset_path is not None:
        # A bundled preset reached as a base is consumed exactly as one reached
        # by name is (:func:`~.build_profile_presets._load_preset_raw`), so an
        # inherited ``app_template:``, ``facility:`` or ``apps:`` never becomes part
        # of what the child resolves to. Confined to the preset branch: the same
        # key in a hand-written parent profile is a profile key, and is refused
        # as one.
        for key in PRESET_ONLY_KEYS:
            base_raw.pop(key, None)
        # Consuming the keys would otherwise lose the one fact they carried:
        # which packaged data this profile's tree came from. Record the preset
        # instead, so a reader can ask
        # :func:`~.build_profile_presets.preset_data_bundle` the same question
        # the deep merge used to answer. Recorded before the recursion, so the
        # list runs nearest-first — the order the merge resolves by.
        if preset_lineage is not None:
            preset_lineage.append(str(extends_value))

    # Recurse: the base may itself extend another profile
    base_raw = _resolve_extends(
        base_raw,
        base_path,
        chain,
        artifacts=artifacts,
        shadow_candidates=shadow_candidates,
        preset_lineage=preset_lineage,
        local_bases=local_bases,
        provenance=provenance,
        provenance_layers=None
        if provenance is None
        else (_base_layer(base_raw, base_path, preset_path),),
    )

    merged = _deep_merge(base_raw, raw)
    if provenance is not None:
        provenance.merge(provenance.snapshot(base_raw), merged, layers)
    # Apply this layer's ``exclude`` to the merged result and consume it. The
    # recursively-resolved ``base_raw`` has already had its own ``exclude``
    # popped, so the only ``exclude`` present here is this layer's own.
    exclude_value = merged.pop("exclude", None)
    if exclude_value is not None:
        _apply_exclude_recorded(
            merged,
            exclude_value,
            artifacts=artifacts,
            shadow_candidates=shadow_candidates,
            provenance=provenance,
            layers=layers,
        )
    return merged


def parsed_config_path(path: tuple[str, ...]) -> tuple[str, ...]:
    """The ``config:`` path a spelling is read under once the document is parsed.

    The parse point renames the retired write-posture leaves to
    ``control_system.writes`` and the retired roster keys to their tier
    spellings; every other path, and every key the parse drops, keeps its
    spelling. The line reader (:func:`~osprey.cli.build_sources.profile_lines`)
    maps each key it reads through this, so a leaf the parse renamed names the
    line of the spelling it was renamed from.

    Args:
        path: A folded ``config:`` path, as segments.
    """
    from .build_profile_document import RETIRED_DEFAULT_TIER_KEY, RETIRED_TIER_KEY

    if path and path[0] == _CONTROL_SYSTEM_SECTION and path[-1] == _document.RETIRED_WRITES_LEAF:
        return (_CONTROL_SYSTEM_SECTION, _document.WRITES_KEY_LEAF)
    if path[:2] == ("modules", "web_terminals"):
        if path[-1] == RETIRED_DEFAULT_TIER_KEY:
            return (*path[:-1], "default_tier")
        if path[-1] == RETIRED_TIER_KEY and "roles" in path:
            return (*path[:-1], "tier")
    return path


def _base_layer(document: dict[str, Any], path: Path, preset_path: Path | None) -> ProfileLayer:
    """The provenance layer of an ``extends`` base: a bundled preset by name, else its file."""
    if preset_path is not None:
        return ProfileLayer(document, preset=preset_path.stem)
    return ProfileLayer(document, path=path)


def merge_layer_delta(
    root_resolved: dict[str, Any],
    delta: dict[str, Any],
    *,
    artifacts: set[str] | None = None,
    shadow_candidates: set[str] | None = None,
    provenance: ConfigProvenance | None = None,
    provenance_layer: ProfileLayer | None = None,
) -> dict[str, Any]:
    """Merge a layer over its resolved root profile.

    The implicit merge a ``tiers/<name>.yml`` file stands for: it carries
    only what differs from the profile it lives under, so it is meaningless on
    its own. The sequence mirrors one ``extends`` layer exactly — the delta's
    ``exclude:`` is consumed first, then the delta wins key-by-key over the
    root, then ``exclude:`` subtracts from the *merged* result — so a render
    resolves identically whether it is spelled as a delta or as an ``extends``
    child.

    Args:
        root_resolved: The root profile, already ``extends``-resolved.
        delta: The render's own layer.
        artifacts: Set collecting the delta's convention-artifact exclusions,
            mutated in place. ``None`` skips recording.
        shadow_candidates: Set collecting the delta's bare library-selection
            exclusions, mutated in place. ``None`` skips recording.
        provenance: Accumulator recording where each leaf of the result came
            from. ``None`` skips recording.
        provenance_layer: The delta's provenance layer, naming its file; an
            in-memory delta (``derived:layer``) when not given. Read only with
            *provenance*.

    Returns:
        A new merged dict; neither argument is mutated.
    """
    layers: tuple[ProfileLayer, ...] = ()
    if provenance is not None:
        layers = (provenance_layer or ProfileLayer(delta, step="layer"),)
    delta = dict(delta)
    exclude_value = delta.pop("exclude", None)
    merged = _deep_merge(root_resolved, delta)
    if provenance is not None:
        provenance.merge(provenance.snapshot(root_resolved), merged, layers)
    if exclude_value is not None:
        _apply_exclude_recorded(
            merged,
            exclude_value,
            artifacts=artifacts,
            shadow_candidates=shadow_candidates,
            provenance=provenance,
            layers=layers,
        )
    return merged


def _convention_dir(root_dir: Path, key: str) -> Path:
    """Where the convention *key* sits under *root_dir*; a key that names none, as spelled."""
    from .profile_conventions import convention_for

    convention = convention_for(key)
    return root_dir / (convention.source if convention is not None else key)


def _profile_ships(root_dir: Path, artifact: str) -> bool:
    """Whether the profile carries its own file for a ``"<key>/<name>"`` entry.

    Args:
        root_dir: The profile root the exclusions anchor at.
        artifact: A recorded exclusion, ``"<key>/<name>"``.

    Returns:
        ``True`` when the profile ships that artifact. Markdown categories name
        the artifact without its extension; the directory-shaped ones name the
        directory itself, so both spellings are probed.

        File-shaped categories (``hooks/``) need a third probe. A profile ships
        a hook under the filename the render wires into ``settings.json``
        (``hooks/osprey_writes_check.py``), while the built-in library selects
        the same hook by a readable short name (``writes-check``) — so a bare
        library exclusion arrives here spelled neither way, and only the
        library's own resolution maps one to the other. A short name that
        resolves to nothing is not shipped, which is the answer that keeps the
        unmatched-exclusion warning loud about a misspelling.
    """
    from .profile_conventions import EntryShape, convention_for

    key, _, name = artifact.partition("/")
    base = _convention_dir(root_dir, key) / name
    if base.exists() or (base.parent / f"{base.name}.md").exists():
        return True

    convention = convention_for(key)
    if convention is None or convention.shape is not EntryShape.FILE:
        return False
    from .templates.artifact_library import resolve_artifact

    try:
        library_file = resolve_artifact(key, name)
    except Exception:
        return False
    return (base.parent / library_file.name).is_file()


def _warn_shadowed_bare_exclusions(root_dir: Path, shadow_candidates: set[str]) -> None:
    """Warn when a bare exclusion names a library artifact the profile shadows.

    The one exclusion mistake neither :func:`_warn_unmatched_exclusions` nor the
    build itself can see. A bare entry unselects the built-in artifact, and that
    is all it does — so when the profile *also* ships a file of that name, the
    file keeps rendering and the project comes out byte-identical. Nothing is
    recorded in the exclusion record (by design: no file is omitted), so the
    unmatched-exclusion warning has nothing to look at, and the author reads a
    successful build as a successful exclusion.

    The remedy is the other spelling, so the warning names it: the qualified
    ``<key>/<name>`` form drops the profile's own file, which is what someone
    who shadows an artifact and then excludes it almost always meant.

    Args:
        root_dir: The profile root the exclusions anchor at.
        shadow_candidates: Bare library-selection exclusions recorded by
            :func:`_apply_exclude`, as ``"<key>/<name>"``.
    """
    for artifact in sorted(shadow_candidates):
        if not _profile_ships(root_dir, artifact):
            continue
        key, _, name = artifact.partition("/")
        _LOGGER.warning(
            "Profile %s excludes the bare name %r under %r, but it also ships its own "
            "%r in %s. That file still renders, so the exclusion has no effect. "
            "Did you mean %r? A bare name only unselects the BUILT-IN artifact, which "
            "this profile already shadows; the qualified spelling omits the profile's "
            "own file, which is what makes the built-in version render again.",
            root_dir,
            name,
            key,
            name,
            _convention_dir(root_dir, key),
            artifact,
        )


def _warn_unmatched_exclusions(root_dir: Path, artifacts: set[str]) -> None:
    """Warn about recorded exclusions that match no file under the profile root.

    A misspelled shadow exclusion is otherwise a silent no-op: the artifact it
    meant to drop keeps rendering, and nothing says why. This warns rather than
    raises because a root profile may legitimately exclude something only some
    of its renders carry.

    Args:
        root_dir: The profile root the exclusions anchor at.
        artifacts: Recorded ``"<key>/<name>"`` exclusions.
    """
    for artifact in sorted(artifacts):
        if _profile_ships(root_dir, artifact):
            continue
        key, _, _name = artifact.partition("/")
        _LOGGER.warning(
            "Profile %s excludes %r, but no such artifact exists under %s. The "
            "exclusion has no effect. Check the spelling.",
            root_dir,
            artifact,
            _convention_dir(root_dir, key),
        )


#: The kill-switch hook every shared login's render selects, whatever its file lists.
_WRITES_CHECK_HOOK = "writes-check"


#: The dotted ``config:`` key that gives a render its own web-terminal tier.
_WEB_TERMINALS_ENABLED = "modules.web_terminals.enabled"

#: The ``config:`` key that names the deployment's container runtime, set once per build.
_CONTAINER_RUNTIME = "container_runtime"

#: What an attached render is, whatever its file says: no services of its own,
#: no web-terminal tier of its own. ``(key, value)`` for the top-level facts.
_ATTACHMENT_FACTS: tuple[tuple[str, Any], ...] = (("deploy_services", False), ("services", {}))


def _find_config_path(config: Any, parts: list[str]) -> list[Any]:
    """Every value in ``config`` spelled at the key path ``parts``.

    A ``config:`` block may spell one leaf fully dotted, partly nested or fully
    nested; all three reach the same rendered key.
    """
    found: list[Any] = []
    if not isinstance(config, dict):
        return found
    for key, value in config.items():
        key_parts = str(key).split(".")
        if key_parts != parts[: len(key_parts)]:
            continue
        if len(key_parts) == len(parts):
            found.append(value)
        elif isinstance(value, dict):
            found.extend(_find_config_path(value, parts[len(key_parts) :]))
    return found


def _drop_config_path(config: dict[str, Any], parts: list[str]) -> dict[str, Any]:
    """A copy of ``config`` with every spelling of ``parts`` removed."""
    result: dict[str, Any] = {}
    for key, value in config.items():
        key_parts = str(key).split(".")
        if key_parts == parts[: len(key_parts)]:
            if len(key_parts) == len(parts):
                continue
            if isinstance(value, dict):
                value = _drop_config_path(value, parts[len(key_parts) :])
                if not value:
                    continue
        result[key] = value
    return result


def _refuse_layer_spellings(
    layer: dict[str, Any], layer_rel: str, kind: Any, *, legacy: bool
) -> None:
    """Refuse what a login file may not say: subtraction, attachment, runtime, derived keys.

    A login adds by name, or owns its lists outright under ``lists: own``, so
    ``exclude:`` has no meaning in it. Attachment is a fact of the kind, set
    by the resolver, so a file spelling it is either redundant or wrong. A
    file in the retired layer directory (``legacy``) keeps ``exclude:`` and may restate the
    attachment it gets anyway, but never contradict it. The container runtime
    is a fact of the build, stated in the deployment's own profile and written
    into every render of it, so no layer file, legacy or not, may spell it. A
    ``config:`` key the build renders (:mod:`~osprey.cli.derived_keys`) is
    refused here, on the file's own block, so the refusal names this file
    rather than the merged render's ``profile.yml``.

    Raises:
        BuildProfileError: Naming the file and the offending key.
    """
    article = "an" if kind.value[0] in "aeiou" else "a"
    if not legacy and "exclude" in layer:
        raise BuildProfileError(
            f"{layer_rel} spells 'exclude:'. A {kind.value} cannot take anything away "
            f"from the deployment it belongs to: {article} {kind.value} adds by name; "
            f"edit the deployment's own lists in {PROFILE_FILENAME} instead."
        )
    spelled: list[tuple[str, Any, Any]] = [
        (key, layer[key], forced) for key, forced in _ATTACHMENT_FACTS if key in layer
    ]
    spelled.extend(
        (_WEB_TERMINALS_ENABLED, value, False)
        for value in _find_config_path(layer.get("config"), _WEB_TERMINALS_ENABLED.split("."))
    )
    if _find_config_path(layer.get("config"), [_CONTAINER_RUNTIME]):
        raise BuildProfileError(
            f"{layer_rel} spells {_CONTAINER_RUNTIME!r}. The build sets the deployment's "
            f"runtime once; remove it from {layer_rel} and state it in {PROFILE_FILENAME}."
        )
    for key, value, forced in spelled:
        if legacy and value == forced:
            continue
        raise BuildProfileError(
            f"{layer_rel} spells {key!r}. Every {kind.value} render is attached to its "
            f"deployment: it runs no services and no web-terminal tier of its own, and "
            f"dials the deployment's. The build sets that, so remove {key!r} from "
            f"{layer_rel}; to change what the deployment runs, edit its "
            f"{PROFILE_FILENAME}."
        )
    derived = derived_key_errors(layer.get("config"), layer_rel)
    if derived:
        raise BuildProfileError("Profile validation failed:\n  " + "\n  ".join(derived))


def _strip_attachment(layer: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``layer`` without its (already checked) attachment spellings."""
    stripped = {k: v for k, v in layer.items() if k not in dict(_ATTACHMENT_FACTS)}
    if isinstance(stripped.get("config"), dict):
        stripped["config"] = _drop_config_path(
            stripped["config"], _WEB_TERMINALS_ENABLED.split(".")
        )
    return stripped


def _attach(
    merged: dict[str, Any], *, provenance: ConfigProvenance | None = None
) -> dict[str, Any]:
    """Set the attachment facts every login render carries.

    With *provenance*, the facts it sets are recorded as ``derived:attachment``.
    """
    before = None if provenance is None else provenance.snapshot(merged)
    attached = dict(merged)
    for key, forced in _ATTACHMENT_FACTS:
        attached[key] = forced.copy() if isinstance(forced, dict) else forced
    config = attached.get("config")
    config = (
        _drop_config_path(config, _WEB_TERMINALS_ENABLED.split("."))
        if isinstance(config, dict)
        else {}
    )
    config[_WEB_TERMINALS_ENABLED] = False
    attached["config"] = config
    if provenance is not None and before is not None:
        provenance.derive(before, attached, "attachment", forced=(_WEB_TERMINALS_ENABLED,))
    return attached


#: The top-level keys a ``lists: own`` login takes from its own file alone:
#: what the agent IS. The host's values never reach that render, so a key the
#: login leaves out is absent from the render rather than inherited.
_LOGIN_OWNED_KEYS: tuple[str, ...] = (
    "name",
    "hooks",
    "rules",
    "skills",
    "agents",
    "output_styles",
    "web_panels",
    "default_panel",
    "claude_md_template",
    "channel_finder_mode",
)

#: The top-level key a login sets over the host's value when it names one: a
#: login that names no model, or ``model: null``, runs the host's.
_MODEL_KEY = "model"

#: The top-level keys :func:`compose_own_render` decides itself rather than
#: laying the login's value over the host's.
_COMPOSED_KEYS: frozenset[str] = frozenset(
    {*_LOGIN_OWNED_KEYS, _MODEL_KEY, "mcp_servers", "config", "provenance"}
)

#: The login key that says whether its lists add to the host's or are its own.
LISTS_KEY = "lists"
#: The ``lists`` value of a narrow login, whose lists are its whole selection.
LISTS_OWN = "own"

_CLAUDE_CODE_SECTION = "claude_code"
_CONTROL_SYSTEM_SECTION = "control_system"
#: The one posture a shared login's render holds, whatever its host or its file says.
_SHARED_WRITES = "never"


def _flatten_section(config: dict[str, Any], section: str) -> dict[str, Any]:
    """A copy of ``config`` with every key under ``section`` spelled fully dotted.

    Keys outside ``section`` keep their spelling and order. Two configs whose
    ``section`` entries are both flattened merge leaf by leaf — a nested
    ``claude_code: {permissions: {deny: [...]}}`` and a dotted
    ``claude_code.permissions.deny`` become one key whose lists union — rather
    than surviving as two spellings of one path.

    A partly-nested key such as ``claude_code: {permissions.deny: [...]}`` is
    one more spelling of the same path and is flattened like the rest. Below
    the second segment (``claude_code.servers``, ``claude_code.permissions``)
    the keys are names, not paths: a mapping there whose own keys contain a
    dot (a server named with one) is kept whole under its path, since the
    build applies a mapping-form key verbatim and splitting it would address a
    different, nested place.
    """
    result: dict[str, Any] = {}

    def walk(node: dict[str, Any], prefix: list[str]) -> None:
        if len(prefix) >= 2 and any("." in str(key) for key in node):
            result[".".join(prefix)] = node
            return
        for key, value in node.items():
            path = [*prefix, *str(key).split(".")]
            if isinstance(value, dict) and value:
                walk(value, path)
            else:
                result[".".join(path)] = value

    for key, value in config.items():
        parts = str(key).split(".")
        if parts[0] != section:
            result[key] = value
        elif isinstance(value, dict) and value:
            walk(value, parts)
        else:
            result[key] = value
    return result


def _drop_config_leaves(
    node: dict[str, Any], drop: Any, prefix: tuple[str, ...] = ()
) -> dict[str, Any]:
    """A copy of a config block without the leaves whose dotted path ``drop`` accepts.

    ``drop`` sees each leaf's full path as segments, whatever the spelling —
    dotted, partly nested, nested, or a custom connector's dotted type key —
    and mappings the drop empties are pruned.
    """
    result: dict[str, Any] = {}
    for key, value in node.items():
        path = prefix + tuple(str(key).split("."))
        if isinstance(value, dict) and value:
            value = _drop_config_leaves(value, drop, path)
            if not value:
                continue
        elif drop(path):
            continue
        result[key] = value
    return result


def _is_server_switch(path: tuple[str, ...]) -> bool:
    """Whether a leaf path lies under ``claude_code.servers``."""
    return path[:2] == (_CLAUDE_CODE_SECTION, "servers")


def _is_write_switch(path: tuple[str, ...]) -> bool:
    """Whether a leaf path is a write-posture switch.

    The tier key ``control_system.writes`` in any spelling, and every retired
    ``control_system.*writes_enabled`` leaf (the flat one and each connector
    type's) — a shared login's render holds none of them but its own pin.
    """
    if not path or path[0] != _CONTROL_SYSTEM_SECTION:
        return False
    return (
        path == (_CONTROL_SYSTEM_SECTION, _document.WRITES_KEY_LEAF)
        or path[-1] == _document.RETIRED_WRITES_LEAF
    )


def _is_deny_lift(path: tuple[str, ...]) -> bool:
    """Whether a leaf path is a ``claude_code.permissions.remove_deny`` list.

    A lift grants the host's own render a tool its floor denies. It is a
    privilege of that render, not a fact of the deployment, so it never
    reaches a ``lists: own`` login.
    """
    return path[:3] == (_CLAUDE_CODE_SECTION, "permissions", "remove_deny")


def _edit_door_switches() -> tuple[tuple[str, ...], ...]:
    """The path of every switch door in the deployment-edit door table.

    Read from :data:`~osprey.deployment.web_terminals.roster.DEPLOYMENT_EDIT_DOORS`
    rather than restated, imported here because that module is heavy and this
    one is on the path of every profile read.
    """
    from osprey.deployment.web_terminals.roster import DEPLOYMENT_EDIT_DOORS

    return tuple(tuple(door.key.split(".")) for door in DEPLOYMENT_EDIT_DOORS if door.is_switch)


def _is_edit_door_switch(path: tuple[str, ...]) -> bool:
    """Whether a leaf path spells one of the deployment-edit door switches.

    Every spelling counts — dotted, partly nested or nested — and so does a
    scalar written where the door's section belongs (``web.config_panel: true``).
    """
    for segments in _edit_door_switches():
        if path[: len(segments)] == segments:
            return True
        if len(path) >= 2 and segments[: len(path)] == path:
            return True
    return False


def _drop_write_switches(config: dict[str, Any]) -> dict[str, Any]:
    """A copy of a config block without any write-posture switch (:func:`_is_write_switch`)."""
    return _drop_config_leaves(config, _is_write_switch)


def _pin_write_switches(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` with every write switch removed and ``control_system.writes: never`` pinned.

    Every spelling of the tier key and every retired ``writes_enabled`` leaf is
    dropped, and the tier key is set again, dotted, to ``never``. No retired
    leaf is pinned: the tier key alone states the posture, and a per-type pin
    would keep a retired key alive in every shared render. Dropping a leaf prunes
    a connector block it was the only key of; a host's resolved profile holds
    no such block, because the normalizer has already removed its retired
    leaves (and judged the emptied block).
    """
    from osprey_connectors.types import WRITES_KEY

    pinned = _drop_write_switches(config)
    pinned[WRITES_KEY] = _SHARED_WRITES
    return pinned


def _pin_edit_doors(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` with every deployment-edit door set closed, dotted.

    Each row of :data:`~osprey.deployment.web_terminals.roster.DEPLOYMENT_EDIT_DOORS`
    is pinned: a switch door (the Config panel, gallery writes, the raw
    terminal) has every
    spelling dropped and is set to its closed value; the list door has its
    tool appended to the dotted list, which keeps the floor denies already
    there. The setup tool rewrites the render's own ``config.yml``, the panel
    edits the same file, gallery writes add to what the agent reads and the
    terminal is a shell beside them, so a
    shared login holding any of them would let everyone on the roster change
    the deployment, whatever the host or the login file set.
    """
    from osprey.deployment.web_terminals.roster import DEPLOYMENT_EDIT_DOORS

    pinned = _drop_config_leaves(config, _is_edit_door_switch)
    for door in DEPLOYMENT_EDIT_DOORS:
        if door.is_switch:
            pinned[door.key] = door.closed
            continue
        entries = pinned.get(door.key)
        entries = list(entries) if isinstance(entries, list) else []
        if door.closed not in entries:
            entries.append(door.closed)
        pinned[door.key] = entries
    return pinned


def shared_login_names(host: dict[str, Any]) -> frozenset[str]:
    """The logins the host's ``modules.web_terminals.shared`` names.

    Every roster login opens these, so each one is sealed read-only
    (:func:`seal_login_render`). Read from the host's resolved ``config:`` in
    any spelling; an item that names no login (:func:`shared_app_name`) names
    nothing.

    Args:
        host: The host's resolved root profile.
    """
    from osprey.deployment.web_terminals.roster import shared_app_name

    from .build_profile_emit import effective_web_terminals

    config = host.get("config")
    shared = effective_web_terminals(config if isinstance(config, dict) else {}).get("shared")
    names = (shared_app_name(item) for item in (shared if isinstance(shared, list) else []))
    return frozenset(name for name in names if name is not None)


def is_shared_login(host: dict[str, Any], layer_rel: str) -> bool:
    """Whether the login at *layer_rel* is one the host's ``shared:`` names."""
    return PurePosixPath(layer_rel).stem in shared_login_names(host)


def _judge_shared_posture(
    login_config: dict[str, Any], login_rel: str, login_path: Path | None
) -> None:
    """Refuse a shared login that spells an arming tier word; warn about one that armed.

    A login named by ``shared:`` is always ``never``. The tier key spelled
    ``asked`` or ``allowed`` in the file is refused, naming the login and
    ``shared:``. One the parse point rewrote out of retired ``writes_enabled``
    leaves (the origin :func:`~osprey.cli.build_profile_document.retired_write_origin`
    recorded for the file) is warned about once and pinned ``never``: the
    retired keys arm nothing on a shared login. A document handed in unparsed
    is judged on its retired leaves the same way.
    """
    from osprey_connectors.types import WRITES_KEY

    from .build_profile_document import retired_write_answer

    stem = PurePosixPath(login_rel).stem
    rewritten = login_path is not None and retired_write_origin(login_path) is not None
    arming = next(
        (v for v in _document._tier_key_values(login_config) if v in _document._ARMING_WORDS),
        None,
    )
    if arming is not None and not rewritten:
        raise BuildProfileError(
            f"{login_rel}: a login named by modules.web_terminals.shared cannot spell "
            f"`{WRITES_KEY}: {arming}` — everyone on the roster opens {stem!r}, so it is "
            f"always `{WRITES_KEY}: {_SHARED_WRITES}`. Give write access through a "
            f"person's login, or remove {stem!r} from shared:."
        )
    if arming is not None or retired_write_answer(login_config) == _document._ALLOWED:
        _warn_once(
            login_rel,
            "shared-arms",
            f"{login_rel}: the retired `writes_enabled` keys arm nothing on a login named "
            f"by modules.web_terminals.shared, which is always `{WRITES_KEY}: "
            f"{_SHARED_WRITES}`, so {stem!r} renders `{_SHARED_WRITES}`. Delete the retired "
            "keys",
        )


def _without_host_hook_wiring(config: dict[str, Any]) -> dict[str, Any]:
    """The host's config facts a ``lists: own`` login keeps, without its hook wiring.

    Every ``claude_code.hooks`` declaration leaves, ``PreToolUse`` included. A
    declaration on any other event is the host's own, which a narrow login runs
    only when its own ``config:`` declares it. The host's guards are not handed
    over here: the seal (:func:`seal_login_render`) declares them, so a
    composed and an edited render take the floor from one place.

    Args:
        config: The host's config facts, ``claude_code`` keys fully dotted.

    Returns:
        A copy of *config* without any hook declaration.
    """
    prefix = f"{_CLAUDE_CODE_SECTION}.hooks"
    return {
        key: value
        for key, value in config.items()
        if key != prefix and not key.startswith(f"{prefix}.")
    }


@dataclass(frozen=True)
class GuardFloor:
    """The host guards every login render keeps, whatever composes or edits it.

    Attributes:
        hooks: The host's ``hooks:`` entries that select a library guard, as
            the host spells them — the deployment's replacement file where the
            host names one.
        wiring: The host's ``claude_code.hooks.PreToolUse`` declarations (its
            facility guards).
    """

    hooks: tuple[Any, ...] = ()
    wiring: tuple[Any, ...] = ()

    @classmethod
    def of(cls, host: dict[str, Any]) -> GuardFloor:
        """The floor *host*, a resolved root profile, sets for its logins."""
        from .profile_conventions import GUARD_EVENT, library_guard_hooks, library_selection

        guards = library_guard_hooks()
        host_hooks = host.get("hooks")
        hooks = tuple(
            entry
            for entry in (host_hooks if isinstance(host_hooks, list) else [])
            if (names := library_selection("hooks", [entry])) and names[0] in guards
        )
        config = host.get("config")
        flat = _flatten_section(config if isinstance(config, dict) else {}, _CLAUDE_CODE_SECTION)
        wiring = flat.get(f"{_CLAUDE_CODE_SECTION}.hooks.{GUARD_EVENT}")
        return cls(hooks, tuple(wiring) if isinstance(wiring, list) else ())


def _guard_floor(floor: GuardFloor, hooks: Any) -> list[Any]:
    """The login's ``hooks:`` list with every host library guard it omits appended.

    A guard is a library hook on :data:`~osprey.cli.profile_conventions.GUARD_EVENT`
    (approval, the kill switch, limits, the memory guard). Each one the host
    selects reaches the login as the host spells it unless the login selects
    it already, in either spelling. The kill switch is not part of the floor:
    only a shared login's seal pins it.
    """
    from .profile_conventions import library_selection

    kept = list(hooks) if isinstance(hooks, list) else []
    selected = set(library_selection("hooks", kept))
    for entry in floor.hooks:
        name = library_selection("hooks", [entry])[0]
        if name not in selected:
            kept.append(entry)
            selected.add(name)
    return kept


def _guard_wiring_floor(floor: GuardFloor, config: dict[str, Any]) -> dict[str, Any]:
    """*config* with every host facility guard it omits declared again.

    The ``claude_code`` section is flattened first, so a nested and a dotted
    spelling are one path; a key above the guard path is dropped, since the
    only thing it can hold there is a value that would erase the floor (an
    empty mapping, or no mapping at all). A declaration *config* already
    carries is not added again: a merged login holds the host's guards
    already, and a mapping spelling is a group in the rendered settings, so a
    second copy would bind the hook twice.
    """
    from .profile_conventions import GUARD_EVENT

    if not floor.wiring:
        return config
    key = f"{_CLAUDE_CODE_SECTION}.hooks.{GUARD_EVENT}"
    flat = {
        k: v
        for k, v in _flatten_section(config, _CLAUDE_CODE_SECTION).items()
        if not key.startswith(f"{k}.")
    }
    declared = flat.get(key)
    merged = list(floor.wiring)
    for entry in declared if isinstance(declared, list) else []:
        if entry not in merged:
            merged.append(entry)
    flat[key] = merged
    return flat


def _without_null_model(layer: dict[str, Any]) -> dict[str, Any]:
    """*layer* without a ``model: null``, so the host's model runs rather than none."""
    if _MODEL_KEY in layer and layer[_MODEL_KEY] is None:
        return {key: value for key, value in layer.items() if key != _MODEL_KEY}
    return layer


def compose_own_render(
    host: dict[str, Any],
    login: dict[str, Any],
    *,
    shared: bool,
    provenance: ConfigProvenance | None = None,
    provenance_layer: ProfileLayer | None = None,
) -> dict[str, Any]:
    """Compose a ``lists: own`` login's render from its host and its file.

    The login owns what the agent is: every key in :data:`_LOGIN_OWNED_KEYS`
    comes from its file alone, a key it omits being absent rather than
    inherited. Its ``config:`` sits over the host's facts — the host's config
    minus every ``claude_code.servers`` switch (the login states its own
    server set), minus the host's ``remove_deny`` lifts (which grant the host's
    own render), and minus every ``claude_code.hooks`` declaration (the seal
    declares the host's guards); ``claude_code.permissions`` is otherwise kept, so
    the host's floor denies union with the login's own. Under *shared* the
    host's write-posture and deployment-edit-door switches are stripped too,
    for :func:`seal_login_render` to pin; a non-shared narrow login keeps the
    host's. The login's ``mcp_servers`` are added to the host's. A ``model:``
    the login names replaces the host's, served by the host's provider. The
    login's other keys — ``lists``, its ``apps:`` selection, ``panel_presets``
    — lay over the host's as any login's do. Every other top-level key,
    ``provider``, ``provenance`` and ``data`` among them, is the host's
    verbatim, which is what keeps the services and the data
    bundle the deployment's. The per-render keys
    (:data:`~osprey.cli.build_profile_document.RENDER_KEYS`) are the file's,
    read by the render projection, whatever ``lists`` says.

    Guards are a floor, which the seal applies (:func:`seal_login_render`):
    every ``PreToolUse`` hook in force on the host — a library guard its
    ``hooks:`` selects, or a facility guard its ``claude_code.hooks.PreToolUse``
    declares — reaches the login whatever its own list says, so a narrow login
    adds guards but never drops one by omission. The composition hands over
    none of the host's hook wiring itself.

    Args:
        host: The host's resolved root profile.
        login: The login file's document, unresolved.
        shared: Whether the host's ``shared:`` names the login.
        provenance: Accumulator recording where each leaf of the render came
            from: the login's file for what it spells, the host's sources for
            the facts it keeps. ``None`` skips recording.
        provenance_layer: The login's provenance layer, naming its file; an
            in-memory login (``derived:login``) when not given. Read only with
            *provenance*.

    Returns:
        The composed render, before it is sealed or the attachment facts are set.
    """
    render = {
        key: value
        for key, value in host.items()
        if key not in _LOGIN_OWNED_KEYS and key not in RENDER_KEYS and key != "config"
    }
    for key in (*_LOGIN_OWNED_KEYS, *sorted(RENDER_KEYS)):
        if key in login:
            render[key] = login[key]
    if login.get(_MODEL_KEY) is not None:
        render[_MODEL_KEY] = login[_MODEL_KEY]
    # The login's own selection keys (`lists`, its `apps:` choices, panel
    # presets) lay over the host's as any login's do.
    for key, value in login.items():
        if key in _COMPOSED_KEYS or key in RENDER_KEYS:
            continue
        base = host.get(key)
        render[key] = (
            _deep_merge(base, value)
            if isinstance(base, dict) and isinstance(value, dict)
            else value
        )

    login_servers = login.get("mcp_servers")
    if isinstance(login_servers, dict) and login_servers:
        host_servers = host.get("mcp_servers")
        render["mcp_servers"] = _deep_merge(
            host_servers if isinstance(host_servers, dict) else {}, login_servers
        )

    host_config = host.get("config")
    host_config = dict(host_config) if isinstance(host_config, dict) else {}
    login_config = login.get("config")
    login_config = dict(login_config) if isinstance(login_config, dict) else {}
    host_facts = _drop_config_leaves(
        host_config,
        lambda path: (
            _is_server_switch(path)
            or _is_deny_lift(path)
            or (shared and (_is_write_switch(path) or _is_edit_door_switch(path)))
        ),
    )
    facts = _without_host_hook_wiring(_flatten_section(host_facts, _CLAUDE_CODE_SECTION))
    render["config"] = _deep_merge(facts, _flatten_section(login_config, _CLAUDE_CODE_SECTION))
    if provenance is not None:
        provenance.merge(
            provenance.snapshot({**host, "config": facts}),
            render,
            (provenance_layer or ProfileLayer(login, step="login"),),
        )
    return render


@dataclass(frozen=True)
class RenderSeal:
    """What sealing one login's render applies, composed or edited.

    Attributes:
        login_rel: The login file's repo-relative label, for messages.
        floor: The host guards the render keeps (:meth:`GuardFloor.of`).
        shared: Whether the host's ``modules.web_terminals.shared`` names the
            login, so its render is also pinned read-only.
    """

    login_rel: str
    floor: GuardFloor
    shared: bool

    @classmethod
    def of(cls, host: dict[str, Any], login_rel: str) -> RenderSeal:
        """The seal *host*, a resolved root profile, sets for the login at *login_rel*."""
        return cls(login_rel, GuardFloor.of(host), is_shared_login(host, login_rel))


def seal_login_render(render: dict[str, Any], seal: RenderSeal) -> dict[str, Any]:
    """Seal a login's render: the composition's last step, and the edit's.

    Every host guard in the seal's floor is in force — the facility guard
    wiring, then the library guards — whatever the login's lists say. When the
    login is shared, ``control_system.writes`` is also pinned ``never`` with
    every retired leaf dropped, every deployment-edit door is closed,
    ``writes-check`` is selected, and
    :func:`~osprey.deployment.web_terminals.lint.lint_shared_render` checks the
    result. A ``--set`` edit lands after the composition, so the build seals an
    edited render again: a login keeps its host's guards, and a shared one is
    ``never``, whatever the command line says. Sealing a sealed render changes
    nothing.

    Args:
        render: The login's render, composed or edited.
        seal: The floor to apply, and whether the login is shared.

    Returns:
        ``render`` with its ``config`` and ``hooks`` sealed.

    Raises:
        BuildProfileError: If a shared login's pinned render could still write
            or edit the deployment.
    """
    config = render.get("config")
    config = dict(config) if isinstance(config, dict) else {}
    config = _guard_wiring_floor(seal.floor, config)
    hooks = _guard_floor(seal.floor, render.get("hooks"))
    if not seal.shared:
        render["config"] = config
        # A render that selects no hook and gains none keeps its shape.
        if hooks or "hooks" in render:
            render["hooks"] = hooks
        return render

    from .profile_conventions import library_selection

    render["config"] = _pin_edit_doors(_pin_write_switches(config))
    # The kill switch is pinned whatever the list says, in either spelling: a
    # shared render can never write.
    if _WRITES_CHECK_HOOK not in library_selection("hooks", hooks):
        hooks.append(_WRITES_CHECK_HOOK)
    render["hooks"] = hooks

    from osprey.deployment.web_terminals.lint import lint_shared_render

    findings = lint_shared_render(render)
    if findings:
        raise BuildProfileError(f"{seal.login_rel}: {findings[0].message}")
    return render


def seal_recorded(
    render: dict[str, Any], seal: RenderSeal, provenance: ConfigProvenance | None
) -> dict[str, Any]:
    """:func:`seal_login_render`, recording what the seal sets as ``derived:login-seal``.

    A shared login's write pin and closed doors are recorded whatever they held
    before, since the seal sets them regardless; everything else the seal
    changed is recorded where it changed. With no *provenance*, exactly
    :func:`seal_login_render`.
    """
    if provenance is None:
        return seal_login_render(render, seal)
    before = provenance.snapshot(render)
    sealed = seal_login_render(render, seal)
    forced: tuple[str, ...] = ()
    if seal.shared:
        from osprey.deployment.web_terminals.roster import DEPLOYMENT_EDIT_DOORS
        from osprey_connectors.types import WRITES_KEY

        forced = (WRITES_KEY, *(door.key for door in DEPLOYMENT_EDIT_DOORS))
    provenance.derive(before, sealed, "login-seal", forced=forced)
    return sealed


# ── Today's write posture beside the tier's ─────────────────────────────────
#
# The retired posture leaves are rewritten to ``control_system.writes`` per
# document (C-NORM), which is PR-3's per-layer rule. Today's reading was per
# machine instead (``_retired_session_posture`` of the merged section), where a per-type
# ``false`` overrides a flat ``true`` and a leaf on a type no configured target
# reaches arms nothing. The two can differ on a merged render, and an operator
# is told where they do (R2 CF-1 / BE-3, CC-2), once per render (BE-22).

_ALLOWED = "allowed"
_NEVER = "never"
_REVALIDATE = "run `osprey init --revalidate`"
_POSTURE_CHANGE = "posture-change"
_WIDENING = "widening"
_EMPTIED_BLOCK = "emptied-block"


def _set_path(node: dict[str, Any], path: Sequence[str], value: Any) -> None:
    """Set ``value`` at ``path`` beneath ``node``, creating mappings on the way."""
    for part in path[:-1]:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    node[path[-1]] = value


def _retired_leaf_paths(origin: dict[str, Any]) -> dict[tuple[str, ...], Any]:
    """Each leaf of a :func:`retired_write_origin` fragment, by its literal path.

    The paths start at ``control_system``; a connector type is one segment,
    dots and all, as a mapping spells it.
    """
    leaves: dict[tuple[str, ...], Any] = {}
    if _document.RETIRED_WRITES_LEAF in origin:
        leaves[(_CONTROL_SYSTEM_SECTION, _document.RETIRED_WRITES_LEAF)] = origin[
            _document.RETIRED_WRITES_LEAF
        ]
    connector = origin.get("connector")
    if isinstance(connector, dict):
        for name, block in connector.items():
            if isinstance(block, dict) and _document.RETIRED_WRITES_LEAF in block:
                path = (
                    _CONTROL_SYSTEM_SECTION,
                    "connector",
                    str(name),
                    _document.RETIRED_WRITES_LEAF,
                )
                leaves[path] = block[_document.RETIRED_WRITES_LEAF]
    return leaves


def _rendered_control_system(
    config: Any, retired: dict[tuple[str, ...], Any] | None = None
) -> dict[str, Any]:
    """The ``control_system`` section the render writes from a merged ``config:`` mapping.

    Each key applied in order, split on its dots, as ``config_update_fields``
    applies it: a mapping value is assigned whole, and keys inside it are
    written literally. In memory, and only the control-system keys.

    *retired* (leaf paths from :func:`_retired_leaf_paths`) reads the render
    as it was before the normalizer removed those leaves: they are written
    AHEAD of the config, so a later mapping assigned over a leaf's block
    replaces it as it replaces the block's other keys. A mapping that still
    holds the leaf's block is where the leaf was spelled (the normalizer
    leaves the block in place), so the leaf is put back into it.
    """
    tree: dict[str, Any] = {}
    if not isinstance(config, dict):
        return {}
    for path, leaf in (retired or {}).items():
        _set_path(tree, path, copy.deepcopy(leaf))
    for key, value in config.items():
        if not isinstance(key, str):
            continue
        if key != _CONTROL_SYSTEM_SECTION and not key.startswith(f"{_CONTROL_SYSTEM_SECTION}."):
            continue
        parts = key.split(".")
        node: Any = tree
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = node[part]
            if not isinstance(node, dict):
                break
        else:
            assigned = copy.deepcopy(value)
            node[parts[-1]] = assigned
            if isinstance(assigned, dict):
                _reseat_retired(assigned, tuple(parts), retired or {})
    section = tree.get(_CONTROL_SYSTEM_SECTION)
    return section if isinstance(section, dict) else {}


def _reseat_retired(
    assigned: dict[str, Any], at: tuple[str, ...], retired: dict[tuple[str, ...], Any]
) -> None:
    """Put each retired leaf below *at* back into *assigned* when its block is there."""
    for path, leaf in retired.items():
        if len(path) <= len(at) or path[: len(at)] != at:
            continue
        block: Any = assigned
        for part in path[len(at) : -1]:
            block = block.get(part) if isinstance(block, dict) else None
        if isinstance(block, dict):
            block[path[-1]] = copy.deepcopy(leaf)


def _machine(section: dict[str, Any], target: str) -> str:
    try:
        return f"`{target}` (`{resolve_target(section, target)}`)"
    except ValueError:
        return f"`{target}`"


def _warn_once(dedupe: str, check: str, message: str) -> None:
    key = (dedupe, check)
    if key in _document._WARNED_RETIRED_KEYS:
        return
    _document._WARNED_RETIRED_KEYS.add(key)
    _LOGGER.warning("%s; %s", message, _REVALIDATE)


def judge_retired_posture(
    config: Any,
    origin_paths: Sequence[Path],
    label: str,
    dedupe: str,
    *,
    warn: bool = True,
) -> None:
    """Compare today's write posture of a merged render with its tier, and say where they differ.

    Today's reading is what the retired leaves armed per target
    (:func:`~.build_profile_document._retired_session_posture`) in the
    rendered ``control_system`` section with the retired leaves the normalizer removed along the chain
    (:func:`~.build_profile_document.retired_write_origin` of each of
    *origin_paths*, later over earlier) put back as the render applies them
    (:func:`_rendered_control_system`), so a block a later layer's mapping
    replaced keeps no leaf of it: ``allowed`` when it arms
    at least one configured target, else ``never``. The new reading is
    ``tier_writes`` of the rendered section. A render with no retired origin
    on its chain is skipped.

    * A machine configured today only because a retired leaf was its block's
      one key is no longer configured once the leaf is gone: refused when
      today's reading armed it, warned about when it did not (a shipped
      previous-release tier spells an unarmed ``epics`` leaf on deployments
      that configure no EPICS machine, and those keep building for the
      release window).
    * A difference warns "was <today>, now <tier>". Today's reading has two
      words, so an arming tier word agrees with today's ``allowed``: the
      question is whether the render arms, not how it spells that.
    * A tier word that arms (``asked`` or ``allowed``) over a today that armed,
      but only partly armed its configured machines, warns, naming the tier
      word and the machines that become armable.

    Each warning is logged once per *dedupe* key, and never with *warn* off.

    Args:
        config: The merged render's ``config:`` mapping.
        origin_paths: The chain's files, base first, the layer last.
        label: How to name the render in messages.
        dedupe: The render's resolved path, keying the once-only warnings.
        warn: Whether to log the warnings (the refusal is raised either way).

    Raises:
        BuildProfileError: When a retired leaf that armed a configured machine
            was the only key of its connector block.
    """
    origins = [o for o in (retired_write_origin(p) for p in origin_paths) if o]
    if not origins:
        return
    section = _rendered_control_system(config)
    tier = tier_writes(section)
    retired: dict[tuple[str, ...], Any] = {}
    for origin in origins:
        retired.update(_retired_leaf_paths(origin))
    today_section = {
        k: v
        for k, v in _rendered_control_system(config, retired).items()
        if k != _document.WRITES_KEY_LEAF
    }

    configured_now = configured_targets(section)
    lost = [t for t in configured_targets(today_section) if t not in configured_now]
    for machine in lost:
        connector_type = resolve_target(today_section, machine)
        emptied = (
            f"{label}: the `{_CONTROL_SYSTEM_SECTION}.connector.{connector_type}` block holds only "
            f"the retired `{_document.RETIRED_WRITES_LEAF}` leaf, so without it the "
            f"{_machine(today_section, machine)} machine is no longer configured. Set the "
            f"block's connection keys in {PROFILE_FILENAME}, the deployment's to state, or "
            "delete the block"
        )
        if _document._retired_target_armed(today_section, machine):
            raise BuildProfileError(f"{emptied}.")
        if warn:
            _warn_once(dedupe, f"{_EMPTIED_BLOCK}:{connector_type}", emptied)
    if not warn:
        return

    armed = [
        target for target, on in _document._retired_session_posture(today_section).items() if on
    ]
    today = _ALLOWED if armed else _NEVER
    arms = tier_allows(section)
    if bool(armed) != arms:
        _warn_once(
            dedupe,
            _POSTURE_CHANGE,
            f"{label}: write posture was {today}, now {tier}. The retired `writes_enabled` "
            f"keys read per machine (armed today: "
            f"{', '.join(_machine(today_section, t) for t in armed) or 'none'}); "
            f"`{_CONTROL_SYSTEM_SECTION}.writes` reads `{tier}` for every machine. State "
            f"`{_CONTROL_SYSTEM_SECTION}.writes` explicitly",
        )
        return
    if arms:
        armable = [t for t in configured_now if t not in armed]
        if armable:
            _warn_once(
                dedupe,
                _WIDENING,
                f"{label}: `{_CONTROL_SYSTEM_SECTION}.writes: {tier}` lets a session write to "
                f"every configured machine; today only "
                f"{', '.join(_machine(today_section, t) for t in armed)} was armed, so "
                f"{', '.join(_machine(today_section, t) for t in armable)} become armable",
            )


def _refuse_root_lists(resolved: dict[str, Any], where: str) -> None:
    """Refuse a deployment profile spelling ``lists:``, a login-only key.

    ``lists`` says whether one login's card lists the deployment's applications
    or only its own; spelled on the root, every login silent on it would
    inherit it through the merge.
    """
    if "lists" in resolved:
        raise BuildProfileError(
            f"{where} spells `lists`, a login key: it says whether one login's card "
            f"lists the deployment's applications or only its own. Remove it from "
            f"{PROFILE_FILENAME} and set it in tiers/<name>.yml."
        )


def _refuse_unlisted_selection(
    host_resolved: dict[str, Any], layer: dict[str, Any], layer_rel: str
) -> None:
    """Refuse a login selecting an application the deployment does not list.

    An application is on when the deployment's profile lists it; a login
    selects from that list and never adds to it.
    """
    selected = layer.get("apps")
    if not isinstance(selected, dict):
        return
    listed = host_resolved.get("apps")
    listed_names = {str(name) for name in listed} if isinstance(listed, dict) else set()
    unlisted = sorted({str(name) for name in selected} - listed_names)
    if unlisted:
        names = ", ".join(f"apps.{name}" for name in unlisted)
        raise BuildProfileError(
            f"{layer_rel} selects {names}, which the deployment's {PROFILE_FILENAME} "
            f"does not list. A login selects only applications the deployment runs; "
            f"list them under apps: in {PROFILE_FILENAME} or remove them from {layer_rel}."
        )


def _refuse_login_image_platform(layer: dict[str, Any], layer_rel: str) -> None:
    """Refuse a login naming ``images.platform``.

    The images are the deployment's: every image build reads the facility
    config, so a login's own platform would render a ``FROM`` its images are
    not built for.
    """
    from .build_profile_emit import effective_config_subtree

    config = layer.get("config")
    if not isinstance(config, dict):
        return
    images_keys = {
        key: value
        for key, value in config.items()
        if key == "images" or (isinstance(key, str) and key.startswith("images."))
    }
    if "platform" in effective_config_subtree(images_keys, ("images",)):
        raise BuildProfileError(
            f"{layer_rel} names images.platform, which only the deployment's "
            f"{PROFILE_FILENAME} states: every login runs the images it builds. "
            f"Move it to {PROFILE_FILENAME} or remove it from {layer_rel}."
        )


def _refuse_login_deployment_keys(
    layer: dict[str, Any], layer_rel: str, layer_path: Path | None
) -> None:
    """Refuse a login's ``config:`` path the deployment alone decides.

    A path that is a manifest key, or lies below one, and that the settings
    registry scopes to the deployment is refused, naming the file and, when the
    file is at hand, the line. A retired spelling is judged as the key the
    parse reads it under. A path under no manifest key keeps the login's say,
    and so does an empty mapping: a retired spelling the reader rewrote leaves
    one behind, and it states nothing.
    """
    from osprey.settings_registry import Scope, registry

    from .build_sources import profile_lines

    settings = registry()
    for dotted, value in config_leaves(layer.get("config")).items():
        if isinstance(value, dict):
            continue
        segments = parsed_config_path(tuple(dotted.split(".")))
        if (
            not settings.is_keyed(segments)
            or settings.scope_of_path(segments) is not Scope.DEPLOYMENT
        ):
            continue
        where = layer_rel
        if layer_path is not None:
            try:
                text = Path(layer_path).read_text(encoding="utf-8")
            except OSError:
                pass
            else:
                where = f"{layer_rel}:{profile_lines(text).line_of(dotted)}"
        raise BuildProfileError(
            f"{where} sets {dotted}, which the deployment decides for every login: "
            f"set it in {PROFILE_FILENAME} and remove it from {layer_rel}."
        )


def _config_path(key: Any) -> tuple[str, ...]:
    return tuple(str(key).split("."))


def _without_shadowing_keys(
    config: dict[str, Any], person_config: dict[str, Any]
) -> dict[str, Any]:
    """*config* without the keys that would outrank a leaf *person_config* sets.

    A ``config:`` block is a bag of dotted keys read deeper-key-wins, so a key
    spelled deeper than the person's own spelling of the same leaf would beat
    it — ``web.theme: retro`` over a person's ``web: {theme: dark}``. Such a
    key addresses something the person sets, so it is dropped; a key the
    person spells identically is left for the merge to replace in place.
    """
    leaves = [_config_path(dotted) for dotted in config_leaves(person_config)]
    spelled = set(person_config)

    def shadows(key: Any) -> bool:
        if key in spelled:
            return False
        path = _config_path(key)
        return any(path[: len(leaf)] == leaf for leaf in leaves)

    return {key: value for key, value in config.items() if not shadows(key)}


def merge_person(
    render: dict[str, Any],
    person: PersonDocument,
    provenance: ConfigProvenance | None = None,
) -> dict[str, Any]:
    """Lay one person's file over their access level's render.

    The person's ``config:`` leaves win, whichever spelling either side uses;
    ``skills:`` unions with the render's, so a person only adds skills. Each
    leaf and field the person sets is recorded with the person file as its
    source. A person file with nothing under either key leaves *render* as it
    is.

    Args:
        render: The access level's render, merged or composed, not yet sealed.
        person: The accepted person file.
        provenance: Accumulator to record the person's merge into; ``None``
            skips recording.

    Returns:
        The person's render, before the seal.
    """
    delta: dict[str, Any] = {}
    if person.config:
        delta["config"] = person.config
    if person.skills:
        delta["skills"] = list(person.skills)
    if not delta:
        return render
    before = provenance.snapshot(render) if provenance is not None else None
    base = render
    config = render.get("config")
    if person.config and isinstance(config, dict):
        base = {**render, "config": _without_shadowing_keys(config, person.config)}
    merged = _deep_merge(base, delta)
    if provenance is not None:
        provenance.merge(before, merged, (ProfileLayer(delta, path=person.path),))
    return merged


def render_document(
    host_resolved: dict[str, Any],
    layer: dict[str, Any],
    layer_rel: str,
    *,
    legacy: bool = False,
    artifacts: set[str] | None = None,
    shadow_candidates: set[str] | None = None,
    host_chain: Sequence[Path] = (),
    layer_path: Path | None = None,
    warn: bool = True,
    provenance: ConfigProvenance | None = None,
    person: PersonDocument | None = None,
) -> dict[str, Any]:
    """The profile document one login renders from.

    The one answer to "what does this login render": init, lint and the build
    each read a render's privileges off this document, so none of them can
    judge a narrow or shared login as a plain merge it never is.

    * ``legacy`` — a file in the retired layer directory keeps its old
      meaning, ``exclude:`` included, for as long as it is still read
      (``osprey init --revalidate`` rewrites it into ``tiers/``);
    * a ``lists: own`` login is composed from the host and its file
      (:func:`compose_own_render`);
    * every other login is merged over the host, a ``model: null`` dropped
      first so the host's model runs;
    * a *person* bound to the login is then merged over the result
      (:func:`merge_person`): their settings win, their skills only add.

    Every login outside the retired directory, and every shared one, is then
    sealed (:func:`seal_login_render`), so it keeps its host's guards. A login the
    host's ``modules.web_terminals.shared`` names is judged first
    (:func:`_judge_shared_posture`) and its seal also pins it read-only:
    everyone on the roster opens it, so it never writes or edits the
    deployment. Every other login is judged on its retired posture leaves
    (:func:`judge_retired_posture`).

    Args:
        host_resolved: The host's resolved root profile.
        layer: The login's document, unresolved.
        layer_rel: The login's repo-relative label, for messages; its stem is
            the name ``shared:`` lists.
        legacy: Whether the layer sits in the retired layer directory.
        artifacts: Passed to :func:`merge_layer_delta` for a legacy layer.
        shadow_candidates: Passed to :func:`merge_layer_delta` for a legacy layer.
        host_chain: The host's ``extends`` chain as resolved paths, base first.
            With *layer_path*, where the retired posture leaves each document
            spelled are looked up (:func:`judge_retired_posture`); a caller
            holding no files passes neither, and the check is skipped.
        layer_path: The layer's file.
        warn: Whether :func:`judge_retired_posture` logs its warnings.
        provenance: Accumulator, already holding the host's sources, that
            records the login's merge or composition, the person's merge and
            the seal. ``None`` skips recording.
        person: The accepted person file of one person on this login, or
            ``None`` for the login's own render.

    Returns:
        The rendered document, before the attachment facts are set.

    Raises:
        BuildProfileError: If a shared login spells ``control_system.writes:
            allowed`` or its sealed render could still write or edit the
            deployment, if a login selects an application the deployment does
            not list, if a login sets a configuration key the deployment
            decides, or if an armed machine's connector block held only a
            retired posture leaf.
    """
    seal = RenderSeal.of(host_resolved, layer_rel)
    shared = seal.shared

    def login_layer(document: dict[str, Any]) -> ProfileLayer | None:
        if provenance is None:
            return None
        if layer_path is not None:
            return ProfileLayer(document, path=layer_path)
        return ProfileLayer(document, step="login")

    if legacy:
        stripped = _strip_attachment(layer)
        rendered = merge_layer_delta(
            host_resolved,
            stripped,
            artifacts=artifacts,
            shadow_candidates=shadow_candidates,
            provenance=provenance,
            provenance_layer=login_layer(stripped),
        )
    else:
        _refuse_unlisted_selection(host_resolved, layer, layer_rel)
        _refuse_login_image_platform(layer, layer_rel)
        _refuse_login_deployment_keys(layer, layer_rel, layer_path)
        if layer.get(LISTS_KEY) == LISTS_OWN:
            rendered = compose_own_render(
                host_resolved,
                layer,
                shared=shared,
                provenance=provenance,
                provenance_layer=login_layer(layer),
            )
        else:
            login = _without_null_model(layer)
            rendered = _deep_merge(host_resolved, login)
            merged_layer = login_layer(login)
            if provenance is not None and merged_layer is not None:
                provenance.merge(provenance.snapshot(host_resolved), rendered, (merged_layer,))
    if person is not None:
        rendered = merge_person(rendered, person, provenance)
    if shared:
        login_config = layer.get("config")
        _judge_shared_posture(
            login_config if isinstance(login_config, dict) else {}, layer_rel, layer_path
        )
    if shared or not legacy:
        rendered = seal_recorded(rendered, seal, provenance)
    if not shared:
        origin_paths = [*host_chain, *([layer_path] if layer_path is not None else [])]
        judge_retired_posture(
            rendered.get("config"),
            origin_paths,
            layer_rel,
            str(Path(layer_path).resolve()) if layer_path is not None else layer_rel,
            warn=warn,
        )
    # The per-render keys are the card's, read from the file by the render
    # projection; no profile field holds them, so the document they are parsed
    # into does not carry them.
    return {key: value for key, value in rendered.items() if key not in RENDER_KEYS}


@dataclass(frozen=True)
class ResolvedProfileDocument:
    """One profile document resolved into what the build actually reads.

    Attributes:
        raw: The fully resolved profile mapping — ``extends`` consumed and, for
            a layer, merged over its root.
        root_dir: The profile root every profile-relative path anchors at
            (declared sources, convention directories, ``.env``, hash material). For a
            layer this is the directory *above* ``tiers/``, never the
            delta's own parent.
        is_layer: Whether the document was resolved as a layer.
        excluded_artifacts: Convention-dir artifacts the resolved profile
            excludes, as ``"<key>/<name>"`` (e.g. ``"agents/orbit-writer"``).
            The build omits these files, and ownership derivation scans the
            post-exclude set — so excluding a shadow restores the framework's
            own version of that artifact.
        inherited_preset: The bundled preset nearest this document on its
            ``extends`` chain, or ``None`` when the chain reaches none. It is
            the only surviving trace of the preset-side ``app_template:`` the
            chain consumed, and so the answer to "which packaged data bundle is
            this profile's tree from" for a profile that records no
            ``provenance:`` block of its own.
        extends_files: The non-preset files the ``extends`` chain read, nearest
            first; bundled presets are not listed. A repository's profile admits
            only files under its root (:func:`refuse_inputs_outside_repository`).
        seal: How the login's render was sealed (:func:`seal_login_render`),
            which a ``--set`` edit of it is sealed with again; ``None`` for
            the root and for an unshared file in the retired layer directory.
    """

    raw: dict[str, Any]
    root_dir: Path
    is_layer: bool
    excluded_artifacts: frozenset[str]
    inherited_preset: str | None = None
    extends_files: tuple[Path, ...] = ()
    seal: RenderSeal | None = None


def resolve_profile_document(
    raw: dict[str, Any],
    profile_path: Path,
    *,
    warn: bool = True,
    root_overlays: Sequence[dict[str, Any]] = (),
    root_overlay_paths: Sequence[Path] = (),
    provenance: ConfigProvenance | None = None,
    person: PersonDocument | None = None,
) -> ResolvedProfileDocument:
    """Resolve a profile document, following the implicit render merge.

    The one place that decides what a profile file *means*. A file under
    ``tiers/`` beside a ``profile.yml`` carries only a delta: living there
    is its inheritance, so it is resolved against that root rather than on its
    own, and everything it names anchors at the root. Every other file resolves
    standalone through its ``extends`` chain.

    Both the loader and the content hash go through here, which is what keeps a
    render's built project and its staleness hash describing the same merge.

    Args:
        raw: The profile document as read.
        profile_path: Where that document lives — the classification is made
            from its location, not its contents.
        warn: Whether to log the exclusion diagnostics — exclusions that match
            no file, and bare exclusions a profile file shadows. ``False`` for
            the hash path, which resolves the same
            document a build already loaded — without it every build reports
            each one twice, and a warning that repeats is one people learn to
            skip. The loader is the user-facing surface, so it keeps the
            warnings. The same flag gates the write-posture warnings of
            :func:`judge_retired_posture`.
        root_overlays: Host-variant overlays, already read. They lay over the
            DEPLOYMENT — the root ``profile.yml`` — before its ``extends`` is
            resolved: over ``raw`` when it is the root, over the root beside
            it when ``raw`` is a login. A layer therefore sees the
            variant only through the root it merges over, and the layer-file
            refusals judge what the layer file itself spells, never what the
            host's variant said.
        root_overlay_paths: The files *root_overlays* were read from, in the
            same order, for *provenance* to name; an overlay without one is
            recorded as ``derived:overlay``.
        provenance: Accumulator recording where each ``config:`` leaf and
            top-level field of the resolved document came from, through every
            merge step. ``None`` skips recording.
        person: An accepted person file to render for: merged over the
            access level *profile_path* names (:func:`render_document`), whose
            seal and attachment then apply unchanged.

    Returns:
        The resolved document and its anchor.

    Raises:
        BuildProfileError: If a person is given for anything but a file in
            ``tiers/``, if a layer declares ``extends``, if the root
            of a layer is missing or is not a YAML mapping, or if
            ``extends`` resolution fails.
        FacilityBuildError: ``profile-invalid`` when a layer sets
            ``simulation.models`` on a VA-baselined render.
    """
    root_dir, kind = resolve_profile_root(profile_path)
    is_layer = bool(kind)
    if person is not None and (
        kind is not ProfileKind.TIER
        or Path(profile_path).resolve().parent.name in RETIRED_LAYER_DIRS
    ):
        raise BuildProfileError(
            f"{person.label} is rendered over an access level, a file in "
            f"{TIERS_DIRNAME}/, and {profile_path} is not one."
        )
    normalized = dict(raw)
    artifacts: set[str] = set()
    shadowed: set[str] = set()
    lineage: list[str] = []
    local_bases: list[Path] = []

    def finish(
        resolved: dict[str, Any], as_delta: bool, seal: RenderSeal | None = None
    ) -> ResolvedProfileDocument:
        """Report the exclusion diagnostics, then package the result.

        Both branches end the same way, and they must: the diagnostics read the
        exclusion sets every layer of either branch fed, so a branch that
        skipped one would leave that whole shape of profile without the warning.
        """
        if warn:
            _warn_unmatched_exclusions(root_dir, artifacts)
            _warn_shadowed_bare_exclusions(root_dir, shadowed)
        return ResolvedProfileDocument(
            resolved,
            root_dir,
            as_delta,
            frozenset(artifacts),
            lineage[0] if lineage else None,
            tuple(local_bases),
            seal,
        )

    def root_layers(document: dict[str, Any], path: Path) -> tuple[ProfileLayer, ...] | None:
        """The provenance layers of a root and the host-variant overlays laid over it."""
        if provenance is None:
            return None
        overlay_paths: list[Path | None] = [*root_overlay_paths]
        overlay_paths += [None] * (len(root_overlays) - len(overlay_paths))
        return (
            ProfileLayer(document, path=path),
            *(
                ProfileLayer(overlay, path=overlay_path)
                if overlay_path is not None
                else ProfileLayer(overlay, step="overlay")
                for overlay, overlay_path in zip(root_overlays, overlay_paths, strict=False)
            ),
        )

    if not is_layer:
        layers = root_layers(normalized, profile_path)
        for overlay in root_overlays:
            normalized = _deep_merge(normalized, overlay)
        chain: list[Path] = []
        resolved = _resolve_extends(
            normalized,
            profile_path,
            chain,
            artifacts=artifacts,
            shadow_candidates=shadowed,
            preset_lineage=lineage,
            local_bases=local_bases,
            provenance=provenance,
            provenance_layers=layers,
        )
        judge_retired_posture(
            resolved.get("config"),
            chain[::-1],
            str(profile_path),
            str(Path(profile_path).resolve()),
            warn=warn,
        )
        _refuse_root_lists(resolved, str(profile_path))
        return finish(resolved, False)

    layer_dir = Path(profile_path).resolve().parent.name
    layer_rel = f"{layer_dir}/{Path(profile_path).name}"
    retired_tier = layer_dir in RETIRED_LAYER_DIRS

    if "extends" in normalized:
        raise BuildProfileError(
            f"{kind.value.capitalize()} {profile_path} declares 'extends'. A file in "
            f"{layer_dir}/ already inherits from the {PROFILE_FILENAME} beside "
            f"it, so a second base would be ambiguous. "
            f"Remove the 'extends' key; to change what every render of this deployment "
            f"inherits, edit {root_dir / PROFILE_FILENAME} instead."
        )

    if "machine" in normalized:
        from osprey_facility.errors import FacilityBuildError

        raise FacilityBuildError(
            "profile-invalid",
            layer_rel,
            [layer_rel],
            f"remove `machine:` from {layer_rel}",
            record_kind="path",
            detail=(
                f"a {kind.value} names `machine:`, and every render of a deployment "
                f"drives the machine the root {PROFILE_FILENAME}'s `machine:` names"
            ),
        )

    _refuse_layer_spellings(normalized, layer_rel, kind, legacy=retired_tier)

    root_path = root_dir / PROFILE_FILENAME
    root_raw = _read_profile_document(root_path)
    if not isinstance(root_raw, dict):
        raise BuildProfileError(f"Profile root must be a YAML mapping: {root_path}")
    host_layers = root_layers(root_raw, root_path)
    for overlay in root_overlays:
        root_raw = _deep_merge(root_raw, overlay)
    host_chain: list[Path] = []
    root_resolved = _resolve_extends(
        dict(root_raw),
        root_path,
        host_chain,
        artifacts=artifacts,
        shadow_candidates=shadowed,
        preset_lineage=lineage,
        local_bases=local_bases,
        provenance=provenance,
        provenance_layers=host_layers,
    )
    _refuse_root_lists(root_resolved, str(root_path))
    from .build_profile_load import render_served_models_error

    # A served-model list on a target the deployment's container serves is the
    # more specific stop, so it is reported ahead of the scope refusal the same
    # file earns when it also moves itself onto that target.
    if not retired_tier:
        served_error = render_served_models_error(
            normalized, _deep_merge(root_resolved, normalized), layer_rel
        )
        if served_error is not None:
            raise served_error
    # The delta goes into the merge unresolved on purpose: it carries no
    # ``extends:`` of its own (rejected above), and _resolve_extends would
    # consume its ``exclude:`` against its own layer instead of against the
    # root, silently dropping the exclusion.
    merged = _attach(
        render_document(
            root_resolved,
            normalized,
            layer_rel,
            legacy=retired_tier,
            artifacts=artifacts,
            shadow_candidates=shadowed,
            host_chain=host_chain[::-1],
            layer_path=Path(profile_path),
            warn=warn,
            provenance=provenance,
            person=person,
        ),
        provenance=provenance,
    )
    served_error = render_served_models_error(normalized, merged, layer_rel)
    if served_error is not None:
        raise served_error
    seal = RenderSeal.of(root_resolved, layer_rel)
    if retired_tier and not seal.shared:
        return finish(merged, True)
    return finish(merged, True, seal)


# ---------------------------------------------------------------------------
# Profile content hashing
# ---------------------------------------------------------------------------


#: The fold label of a mounted machine root (the profile's ``machine:`` key).
MACHINE_INPUT_LABEL = "machine"

#: The fold label of a facility tree's engine declaration (``simulation/engines.yaml``).
ENGINE_DECLARATION_LABEL = "engine-declaration"

#: The fold label prefix of a declared engine path or wheel; its tree-relative path follows.
ENGINE_PACKAGE_LABEL_PREFIX = "engine:"

#: The directory of byte-code a declared source package never counts as content.
_BYTECODE_DIR = "__pycache__"


def _fold_source_tree(
    digest: Any,
    label: str,
    source: Path,
    *,
    skip: Callable[[str], bool] | None = None,
) -> None:
    """Fold one file-or-directory build input into ``digest``, in place.

    Every regular file under ``source`` contributes its path relative to
    ``source`` (posix separators, so the digest matches across platforms) NUL-
    joined with the SHA-256 of its bytes. Entries are sorted by that relative
    path, and directories themselves contribute nothing — only their files —
    so the digest depends on content alone and not on filesystem walk order.

    ``skip`` is passed for an application directory (:attr:`ProfileInput.build_output`):
    it is handed each file's relative path and answers whether that file is build
    output rather than build input.

    A ``source`` that does not exist folds only its ``label``: the profile keys
    that name it are already in the canonical JSON, so a vanished tree still
    reads differently from a populated one without this function having to
    invent a marker for it.

    Version-control metadata (a ``.git`` file or directory at any depth,
    :func:`~osprey_facility.roots.is_vcs_metadata`) is never folded: a submodule
    or nested clone's own bookkeeping is not build input. The ``machine`` input
    (:data:`MACHINE_INPUT_LABEL`) folds only what
    :func:`~osprey_facility.roots.is_machine_entry` admits, so the machine
    root's own copies of the deployment content directories do not move the hash.

    Two limits of the walk, both deliberate:

    * Symlinks. A symlinked *file* is folded — ``is_file`` and ``read_bytes``
      both follow it — and so is a ``source`` that is itself a symlink to a
      directory, which arrives here already resolved. A link whose target is
      outside the repository, however many directory links lead to it, never
      reaches the fold: :func:`refuse_inputs_outside_repository` refuses it
      before hashing. A
      nested *directory* link that resolves inside the repository is the one
      thing still outside the digest: ``rglob`` does not recurse into it, while
      ``shutil.copytree`` (``symlinks=False``) follows it and copies its
      contents into the project, so edits behind that link do not move the
      hash. Recursing resolved targets would change the pinned algorithm and is
      left to the maintainer.
    * Unicode. Relative paths are folded as their UTF-8 bytes with no
      normalization, so cross-platform determinism is guaranteed for ASCII
      names; a non-ASCII name stored NFD on one filesystem and NFC on another
      hashes differently.
    """
    import hashlib

    from osprey_facility.roots import FacilityRoots, is_machine_entry, is_vcs_metadata

    # The machine input is listed only when mounted, so its tree folds as the
    # machine root of a mounted pair: the content root is never walked here and
    # only has to differ from ``source`` for ``is_machine_entry`` to see a mount.
    machine_roots = (
        FacilityRoots(machine=source, content=Path()) if label == MACHINE_INPUT_LABEL else None
    )
    if source.is_dir():
        entries = []
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            if is_vcs_metadata(relative):
                continue
            if machine_roots is not None and not is_machine_entry(machine_roots, relative):
                continue
            rel = relative.as_posix()
            if skip is not None and skip(rel):
                continue
            entries.append((rel, path))
        entries.sort(key=lambda entry: entry[0])
    elif source.is_file():
        entries = [(source.name, source)]
    else:
        entries = []

    digest.update(label.encode("utf-8"))
    digest.update(b"\0")
    for rel_posix, path in entries:
        digest.update(rel_posix.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        digest.update(b"\0")


def profile_triggers_material(
    resolved: dict[str, Any], profile_dir: Path
) -> tuple[str, Path] | None:
    """The trigger file ``dispatch.triggers`` names, when it lives with the profile.

    Resolved by :func:`~osprey.cli.build_profile_presets.resolve_triggers_path`,
    the resolver the build copies the file through. A bundled trigger file is
    never returned: it moves with the package, not with the profile, and
    folding it would mark every build out of date on an upgrade. The value is
    read from the unvalidated resolved dict, so any shape other than a
    non-empty string yields ``None`` rather than an error.

    Args:
        resolved: The profile after ``extends`` (and layer) resolution.
        profile_dir: The profile root the trigger path anchors at.

    Returns:
        The spelled path normalised to POSIX form (``./triggers.yml`` keys as
        ``triggers.yml``) and the file it resolves to, or ``None`` when the
        profile names no trigger file beside it.
    """
    dispatch = resolved.get("dispatch")
    if not isinstance(dispatch, dict):
        return None
    triggers = dispatch.get("triggers")
    if not isinstance(triggers, str) or not triggers:
        return None
    source = resolve_triggers_path(profile_dir, triggers)
    if source is None or source.bundled:
        return None
    return PurePosixPath(triggers).as_posix(), source.path


def _fold_profile_material(digest: Any, inputs: Iterable[ProfileInput]) -> None:
    """Fold the *file* inputs of a profile into ``digest``, in enumeration order.

    The canonical JSON alone captures what a profile says; it cannot see what
    the trees it points at contain. Without this, editing a facility's channel
    database, a rule the agent reads, or the trigger table a dispatcher fires
    on leaves the profile hash untouched and the drift check
    (:func:`osprey.deployment.staleness.check_drift`) stays silent about a
    project that no longer matches its source.

    *inputs* is :func:`profile_inputs`; every entry with a fold label is folded
    and the document entries, which the canonical JSON already covers, are not.
    Eight kinds of input are covered:

    * every declared source the render assembles
      (:func:`~osprey.repo_layout.rendered_sources`), read from exactly where
      the build copies it;
    * every convention directory the profile carries
      (:data:`~osprey.cli.profile_conventions.CONVENTION_SOURCES`, which
      includes the ``project/`` verbatim mirror), folded in sorted key order
      under ``convention:<key>``, so neither reordering the mapping table nor
      moving a convention's directory moves a hash;
    * the trigger file ``dispatch.triggers`` names, when it lives with the
      profile (a bundled trigger file is package content, not profile
      material);
    * every application directory ``apps/<name>/``, under ``app:<name>``,
      minus the vendor files the build fetches into it
      (:func:`~osprey.cli.application_material.app_build_output`), and every
      local-path ``dependencies`` package outside it, under ``package:<path>``;
    * every layer file in ``tiers/`` and the retired layer directory
      (:func:`~osprey.cli.profile_root.layer_files`, the same listing the build
      loop renders from) — the files a deployment's own per-layer projects are
      rendered from. Without them, editing a delta
      moves no hash at all: the deploy-side check would call the build clean,
      no rebuild would follow, and the render already on disk (which
      ``up`` re-renders only when it is *absent*) would keep shipping the
      superseded delta into that render's image;
    * every direct non-dot file of ``users/``, for the deployment's own
      ``profile.yml`` only, under ``person:<file>``: a person's settings move
      the deployment's hash and no layer's;
    * every enabled watchdog's directory, which the render copies whole, so
      editing its instructions or references moves the hash;
    * the host-variant overlay ``.env.variant`` selects, folded last under
      ``variant``. It is folded as file material rather than merged in:
      :func:`_fold_source_tree` contributes the file's NAME beside its content,
      so an edit to the selected overlay and a switch between two
      byte-identical overlays both move the hash, while an overlay this host
      did not select folds nothing.

    Layers are folded as the *direct children* of their layer directory and
    nothing deeper, because that is exactly the set that can be built: a file is
    read as a layer only when its parent directory IS a layer directory
    (:func:`~osprey.cli.profile_root.resolve_profile_root`), so a tree nested
    below it is no more build input than a ``README`` beside ``profile.yml``.
    Suffixes are not filtered — a delta is named by the render catalog, which
    accepts any direct child — while dot-prefixed entries are skipped, matching
    the walk every other convention read uses: a ``.DS_Store`` must not report a
    deployment as stale.

    One consequence, accepted rather than worked around: this is folded for a
    layer too (its root_dir is the profile root), so editing ONE delta
    moves every sibling render's hash as well. That is the same over-report as
    a root edit reaching every render — it costs an idempotent rebuild, where
    subtracting siblings would cost a render that silently no longer matches
    its source.

    A convention directory, the named trigger file, ``tiers/`` or an overlay
    that is absent folds nothing at all, so a profile carrying none of them
    hashes exactly as it did before they existed. Creating an empty convention
    directory does move the hash — it folds its label — which is honest: the
    profile tree changed.

    Args:
        digest: The hash object to update in place.
        inputs: The profile's inputs, as :func:`profile_inputs` lists them.
    """
    for entry in inputs:
        entry.fold(digest)


class ProfileInputRole(StrEnum):
    """What part a file plays in a profile's build."""

    #: ``profile.yml`` and every non-preset file its ``extends`` chain reads.
    DOCUMENT = "document"
    #: The declared sources, the convention directories, the trigger file, the
    #: layer files, the profile-relative service templates and the enabled
    #: watchdogs' directories.
    MATERIAL = "material"
    #: Each ``apps/<name>/`` directory, minus the vendor files the build fetches into it.
    APPLICATION = "application"
    #: Each listed application an installed distribution ships: its
    #: ``<distribution>==<version>``, never its files, which are no repository content
    #: and reach an image only with the distribution.
    INSTALLED = "installed"
    #: Each local-path ``dependencies`` package outside ``apps/``, which the build
    #: turns into a wheel.
    PACKAGE = "package"
    #: The selected host-variant profile.
    OVERLAY = "overlay"
    #: Each file under the deployment's ``users/``: one person's own settings,
    #: which only that person's render and image read.
    PERSON = "person"
    #: The facility tree's engine declaration and each path or wheel it names,
    #: which the engine image installs.
    ENGINE = "engine"


@dataclass(frozen=True)
class ProfileInput:
    """One file or directory a profile's build reads.

    Attributes:
        key: The input as the operator spells it, POSIX; a directory ends in
            ``/``. What a drift refusal names.
        label: The fold label, or ``None`` for a document, which the hash
            covers as resolved JSON rather than as bytes.
        path: Where the input lives.
        role: What part it plays.
        pin: ``<distribution>==<version>`` for an
            :attr:`~ProfileInputRole.INSTALLED` input, folded instead of its
            files; ``None`` for every other role.
        excludes: Paths relative to :attr:`path`, POSIX, whose files the fold
            leaves out because another input folds them: the engine
            declaration and the declared engine paths of a facility tree.

    Raises:
        ValueError: On an empty key, a label that is ``None`` for anything
            but a document or set for a document, or a pin on any role but
            :attr:`~ProfileInputRole.INSTALLED` or missing on it.
    """

    key: str
    label: str | None
    path: Path
    role: ProfileInputRole
    pin: str | None = None
    excludes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("a profile input needs a non-empty key")
        if (self.label is None) != (self.role is ProfileInputRole.DOCUMENT):
            raise ValueError(
                f"profile input {self.key!r}: a label is None exactly when the role is "
                f"{ProfileInputRole.DOCUMENT.value}, not for role {self.role.value} "
                f"with label {self.label!r}"
            )
        if (self.pin is None) == (self.role is ProfileInputRole.INSTALLED):
            raise ValueError(
                f"profile input {self.key!r}: a pin is set exactly when the role is "
                f"{ProfileInputRole.INSTALLED.value}"
            )

    @property
    def in_repository(self) -> bool:
        """Whether the input is repository content: everything but an installed application."""
        return self.role is not ProfileInputRole.INSTALLED

    def fold(self, digest: Any) -> None:
        """Fold this input into *digest*, in place; a document folds nothing.

        A file input folds through :func:`_fold_source_tree`; an installed
        application folds its label and its :attr:`pin`.
        """
        if self.label is None:
            return
        if self.pin is not None:
            digest.update(self.label.encode("utf-8"))
            digest.update(b"\0")
            digest.update(self.pin.encode("utf-8"))
            digest.update(b"\0")
            return
        _fold_source_tree(
            digest,
            self.label,
            self.path,
            skip=self._fold_skip(),
        )

    def _fold_skip(self) -> Callable[[str], bool] | None:
        """Which files under this input the fold leaves out, or ``None`` for none.

        An application's build output, the :attr:`excludes` another input folds,
        and a declared engine source's byte-code, which running it writes.
        """
        build_output = self.build_output
        excluded = self.excludes
        engine = self.role is ProfileInputRole.ENGINE
        if not excluded and not engine:
            return build_output

        def skip(rel: str) -> bool:
            if any(rel == path or rel.startswith(f"{path}/") for path in excluded):
                return True
            if engine and _BYTECODE_DIR in rel.split("/"):
                return True
            return build_output is not None and build_output(rel)

        return skip

    @property
    def build_output(self) -> Callable[[str], bool] | None:
        """Which files under an application the build writes, or ``None`` for any other input.

        :func:`~osprey.cli.application_material.app_build_output`, read when asked:
        an application's ``app.yml`` names its own vendor targets.
        """
        if self.role is not ProfileInputRole.APPLICATION:
            return None
        from .application_material import app_build_output

        return app_build_output(self.path)


def _installed_application_inputs(apps: Any) -> list[ProfileInput]:
    """The inputs of the listed applications installed distributions ship, sorted by name.

    *apps* is the profile's ``apps:`` block as written; an unlisted installed
    application is no input.
    """
    from osprey.apps.origin import listed_installed

    names = [str(name) for name in apps] if isinstance(apps, dict) else []
    return [
        ProfileInput(
            f"apps.{name}",
            f"app:{name}",
            origin.directory,
            ProfileInputRole.INSTALLED,
            pin=f"{origin.distribution}=={origin.version}",
        )
        for name, origin in sorted(listed_installed(names).items())
    ]


def profile_inputs(
    document: ResolvedProfileDocument, *, conventions: bool = True
) -> tuple[ProfileInput, ...]:
    """Every file a build of *document* reads, in fold order.

    The one enumeration of a profile's inputs: the hash folds its material and
    overlay entries, the drift digests key one digest per entry, and the image
    guard keeps every entry in the image.

    Entries come in this order:

    1. documents — the root ``profile.yml``, then the non-preset files the
       ``extends`` chain read, nearest first (:attr:`ResolvedProfileDocument.extends_files`);
    2. material — each declared source present on disk
       (:func:`~osprey.repo_layout.rendered_sources`, labelled by its key, in
       declaration order), the mounted machine root
       when ``machine:`` is set (``machine``) — the machine root, mounted or the
       facility source of a single tree, is followed by the engine declaration
       it holds (``engine-declaration``) and each path or wheel that names
       (``engine:<path>``, in file order), which its own fold leaves out — each existing convention
       directory (``convention:<name>``, sorted by name), the trigger file that
       lives with the profile (``triggers``) and each layer file
       (:func:`layer_fold_label`, in :func:`~osprey.cli.profile_root.layer_files`
       order), then each person file of the deployment's own ``profile.yml``
       (:data:`PERSON_LABEL_PREFIX` plus its file name, sorted by name), then
       each profile-relative service template
       (``services.<name>.template``, sorted by name; a bundled ``osprey.<name>``
       template is package content and has none), then each enabled watchdog's
       directory (``watchdog:<name>``, sorted by name);
    3. applications — each application directory (``app:<name>``, sorted by name),
       then each listed application an installed distribution ships
       (``app:<name>``, sorted by name, folding ``<distribution>==<version>``);
    4. packages — each local-path ``dependencies`` package outside ``apps/``
       (``package:<path>``, in ``dependencies`` order);
    5. the overlay ``.env.variant`` in ``document.root_dir`` selects (``variant``).

    Person files are listed for the deployment's own ``profile.yml`` only,
    never for a ``tiers/`` or ``apps/`` layer, so a person's edit moves the
    deployment's stamp and nothing in any layer render's. Every direct non-dot
    file of ``users/`` is listed: refusing a stray entry is the build's job,
    and a hash that refused would read as "cannot tell" instead of drift.

    Every entry anchors at ``document.root_dir``. A login reads its
    deployment's overlay there, because the variant reaches its render through
    the deployment root.

    Args:
        document: The profile's resolution, from :func:`resolve_profile_document`.
        conventions: ``False`` for a bundled preset, which lists nothing.
            A preset is one file among many in a shared package directory, so
            its neighbours, its own file and any overlay are package content.
    """
    from osprey.repo_layout import display_path, rendered_sources, watchdogs_source_dir
    from osprey.services.watchdog.config import WATCHDOGS_BLOCK

    from .build_profile_watchdogs import enabled_watchdogs
    from .profile_conventions import CONVENTION_DIRS
    from .profile_root import layer_files
    from .variant_selection import VARIANT_DIRNAME, active_variant_overlay

    root = document.root_dir
    entries: list[ProfileInput] = []

    if conventions:
        entries.extend(
            ProfileInput(_document_key(path, root), None, path, ProfileInputRole.DOCUMENT)
            for path in (root / PROFILE_FILENAME, *document.extends_files)
        )

    if not conventions:
        return tuple(entries)

    raw_machine = document.raw.get("machine")
    machine = raw_machine if isinstance(raw_machine, str) and raw_machine.strip() else None
    mounted = machine is not None

    # Every declared source the render assembles, in declaration order: keyed
    # as the operator spells its directory and labelled by its declaration
    # key, so a source that moves keeps its label. An absent source renders
    # nothing and folds nothing. Without ``machine:`` the facility source is
    # the machine root, so it carries the tree's engine inputs.
    for source in rendered_sources():
        candidate = root.joinpath(*source.source_rel.split("/"))
        if not candidate.exists():
            continue
        key = f"{source.source_rel}/"
        if source.key == _FACILITY_SOURCE and not mounted:
            entries.extend(_with_engine_inputs(key, source.key, candidate))
        else:
            entries.append(ProfileInput(key, source.key, candidate, ProfileInputRole.MATERIAL))

    # A mounted machine root (``machine:``). Listed unresolved, as spelled, so
    # the repository walk sees a link that escapes; the build's own resolution
    # refuses a missing or overlapping root, which the enumeration does not
    # judge.
    if machine is not None:
        entries.extend(
            _with_engine_inputs(
                f"{PurePosixPath(machine).as_posix()}/", MACHINE_INPUT_LABEL, root / machine
            )
        )

    # Ordered and labelled by key, so a convention that moves keeps its place
    # and its label; the input key names where it is, as the operator spells it.
    for convention in sorted(CONVENTION_DIRS, key=lambda row: row.key):
        candidate = root / convention.source
        if candidate.exists():
            entries.append(
                ProfileInput(
                    f"{display_path(convention.key)}/",
                    f"convention:{convention.key}",
                    candidate,
                    ProfileInputRole.MATERIAL,
                )
            )

    triggers = profile_triggers_material(document.raw, root)
    if triggers is not None:
        entries.append(
            ProfileInput(triggers[0], "triggers", triggers[1], ProfileInputRole.MATERIAL)
        )

    # Sorted by name, which is the whole ordering rule a flat directory needs;
    # `_fold_source_tree` contributes each delta's own name beside its content
    # digest, so a rename moves the hash exactly as an edit does.
    for _kind, layer in layer_files(root):
        entries.append(
            ProfileInput(
                f"{layer.parent.name}/{layer.name}",
                layer_fold_label(layer),
                layer,
                ProfileInputRole.MATERIAL,
            )
        )

    if not document.is_layer:
        entries.extend(
            ProfileInput(
                f"{USERS_DIRNAME}/{person.name}",
                f"{PERSON_LABEL_PREFIX}{person.name}",
                person,
                ProfileInputRole.PERSON,
            )
            for person in _person_material(root)
        )

    services = document.raw.get("services")
    if isinstance(services, dict):
        for name in sorted(services):
            service = services[name]
            template = service.get("template") if isinstance(service, dict) else None
            if not isinstance(template, str) or not template:
                continue
            template_source = resolve_service_template(root, template)
            if template_source.bundled:
                continue
            entries.append(
                ProfileInput(
                    f"{PurePosixPath(template).as_posix()}/",
                    f"services.{name}.template",
                    template_source.path,
                    ProfileInputRole.MATERIAL,
                )
            )

    entries.extend(
        ProfileInput(
            f"{display_path('watchdogs', name)}/",
            f"watchdog:{name}",
            watchdogs_source_dir(root) / name,
            ProfileInputRole.MATERIAL,
        )
        for name in sorted(enabled_watchdogs(document.raw.get(WATCHDOGS_BLOCK)))
    )

    from .application_material import application_dirs, dependency_package_dirs

    entries.extend(
        ProfileInput(
            f"{APPS_DIRNAME}/{app_dir.name}/",
            f"app:{app_dir.name}",
            app_dir,
            ProfileInputRole.APPLICATION,
        )
        for app_dir in application_dirs(root)
    )
    entries.extend(_installed_application_inputs(document.raw.get("apps")))
    for package in dependency_package_dirs(document.raw.get("dependencies"), root):
        key = _document_key(package, root)
        entries.append(ProfileInput(f"{key}/", f"package:{key}", package, ProfileInputRole.PACKAGE))

    overlay = active_variant_overlay(root)
    if overlay is not None:
        entries.append(
            ProfileInput(
                f"{VARIANT_DIRNAME}/{overlay.name}", "variant", overlay, ProfileInputRole.OVERLAY
            )
        )
    return tuple(entries)


#: The declared source whose directory is the machine root of a single-tree deployment.
_FACILITY_SOURCE = "facility"

#: The fold label of a person file is this prefix plus the file's name.
PERSON_LABEL_PREFIX = "person:"


def _person_material(root: Path) -> list[Path]:
    """Every direct non-dot file of *root*'s ``users/``, sorted by name; none when absent.

    Lenient on purpose, unlike :func:`~osprey.cli.profile_root.person_files`:
    a stray entry still folds, so the hash moves instead of failing.
    """
    users = root / USERS_DIRNAME
    if not users.is_dir():
        return []
    return sorted(
        (child for child in users.iterdir() if not child.name.startswith(".") and child.is_file()),
        key=lambda child: child.name,
    )


def _with_engine_inputs(key: str, label: str, tree: Path) -> list[ProfileInput]:
    """The machine-root input *tree*, then the engine inputs it declares.

    The engine declaration (:data:`ENGINE_DECLARATION_LABEL`) and each path or
    wheel it names (:data:`ENGINE_PACKAGE_LABEL_PREFIX` plus its tree-relative
    path) are inputs of their own, keyed under *key*, and the tree's fold
    leaves them out, so every byte is folded once and an edit to a declared
    source moves only its own input. They are read by
    :func:`~osprey_facility.engine_packages.enumerate_engine_inputs`, which never
    raises on the file's content: a malformed declaration is refused by the
    build, never by the enumeration. A tree declaring nothing is the one input
    it always was.
    """
    from osprey_facility.engine_packages import DECLARATION_FILE, enumerate_engine_inputs

    declared = enumerate_engine_inputs(tree)
    engines = [
        ProfileInput(
            f"{key}{rel}/" if path.is_dir() else f"{key}{rel}",
            ENGINE_DECLARATION_LABEL
            if rel == DECLARATION_FILE
            else f"{ENGINE_PACKAGE_LABEL_PREFIX}{rel}",
            path,
            ProfileInputRole.ENGINE,
        )
        for rel, path in declared
    ]
    tree_input = ProfileInput(
        key,
        label,
        tree,
        ProfileInputRole.MATERIAL,
        excludes=tuple(rel for rel, _ in declared),
    )
    return [tree_input, *engines]


def _document_key(path: Path, root: Path) -> str:
    """A document's key: its path relative to *root* when inside it, else absolute.

    The absolute key is for a profile the repository rule
    (:func:`refuse_inputs_outside_repository`) has not admitted: the hash is
    defined for a profile at any path.
    """
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _is_service_template_label(label: str) -> bool:
    """Whether *label* is a service template's fold label, ``services.<name>.template``."""
    return label.startswith("services.") and label.endswith(".template")


#: The remedy every repository-boundary refusal line ends with.
_MOVE_INSIDE = "Move it into the repository."

#: The remedy a refusal line ends with for a link inside the repository that the copy
#: cannot follow: one that leads back into its own tree or does not resolve.
_REMOVE_LINK = "Remove the link."


@dataclass(frozen=True)
class OutsideInput:
    """One place a repository profile reaches outside its repository.

    Attributes:
        entry: The input that reaches out: its top path is outside, or it holds
            the link.
        link: The link's path relative to ``entry.path``, POSIX, or ``None``
            when the top path itself is outside.
        loops: The descent at ``link`` meets a directory it is still inside, so
            the copy would not end. The link stays inside the repository.
        unresolvable: The link at ``link`` does not resolve (its target is
            missing, or it leads to itself through any number of links), so the
            copy cannot stage it.
    """

    entry: ProfileInput
    link: str | None = None
    loops: bool = False
    unresolvable: bool = False

    @property
    def path(self) -> Path:
        """The outside thing: the link, or the input's top path."""
        return self.entry.path if self.link is None else self.entry.path / self.link


def _links_outside(entry: ProfileInput, root: Path) -> list[OutsideInput]:
    """What a ``copytree(symlinks=False)`` of *entry* cannot stage from inside *root*.

    Directory links are entered, through any number of hops. A link outside *root*
    is reported and not entered. An entry resolving to a directory the descent is
    still inside is reported as a loop and not entered: the copy would not end. A
    directory reached a second way is not walked again, because its first visit
    answered for it. A link that does not resolve is reported and not entered: the
    copy cannot stage it. Everything else a visited directory holds is inside
    *root*, because every directory visited resolves inside it.

    Args:
        entry: The input directory, which resolves inside *root*.
        root: The resolved repository root.

    Returns:
        One record per link, at its path relative to the input, POSIX: the path
        the copy would write, sorted per directory, depth first.
    """
    found: list[OutsideInput] = []
    # An excluded path is an input of its own and answers for its links itself.
    excluded = frozenset(entry.excludes)
    top = entry.path.resolve()
    visited = {top}
    descent = {top}

    def visit(directory: Path, prefix: str) -> None:
        try:
            children = sorted(directory.iterdir(), key=lambda child: child.name)
        except PermissionError:
            return
        for child in children:
            rel = f"{prefix}{child.name}"
            if rel in excluded:
                continue
            if child.is_symlink() and not child.exists():
                found.append(OutsideInput(entry, rel, unresolvable=True))
            elif symlink_escapes(child, root):
                found.append(OutsideInput(entry, rel))
            elif child.is_dir():
                resolved = child.resolve()
                if resolved in descent:
                    found.append(OutsideInput(entry, rel, loops=True))
                elif resolved not in visited:
                    visited.add(resolved)
                    descent.add(resolved)
                    visit(child, f"{rel}/")
                    descent.remove(resolved)

    visit(entry.path, "")
    return found


def inputs_outside_repository(document: ResolvedProfileDocument) -> tuple[OutsideInput, ...]:
    """The inputs of *document* outside its root, or holding a link the copy cannot stage.

    The repository is the profile root, ``document.root_dir``. Both sides are
    resolved, so a symlink whose target lies outside counts as outside: a clone
    does not carry it. An input directory inside the root is walked the way the
    copy that stages it follows it, through directory links, and every link that
    resolves outside, leads back into its own tree or does not resolve is reported
    at the path the copy would write, except under the runtime subtree the fold skips. A bundled
    preset is package content, not a repository, and has none.

    Args:
        document: The profile's resolution, from :func:`resolve_profile_document`.

    Returns:
        The outside entries of :func:`profile_inputs`, in enumeration order,
        each followed by its outside links in path order.
    """
    if is_bundled_preset_dir(document.root_dir):
        return ()
    root = document.root_dir.resolve()
    outside: list[OutsideInput] = []
    for entry in profile_inputs(document):
        if not entry.in_repository:
            continue
        if not entry.path.resolve().is_relative_to(root):
            outside.append(OutsideInput(entry))
            continue
        if not entry.path.is_dir():
            continue
        outside.extend(_links_outside(entry, root))
    return tuple(outside)


def refuse_inputs_outside_repository(document: ResolvedProfileDocument) -> None:
    """Refuse a profile whose input is outside the repository or holds a link the copy cannot stage.

    Called by the profile loaders before validation, so a repository builds
    from a clone or is refused before anything is installed.

    Args:
        document: The profile's resolution, with any command-line edits applied.

    Raises:
        BuildProfileError: One line per outside input or link, in enumeration
            order, naming the profile key, the resolved path and the remedy. A
            link back into its own tree, or a link that does not resolve, names
            the key and the remedy.
    """
    outside = inputs_outside_repository(document)
    if not outside:
        return
    root_document = (document.root_dir / PROFILE_FILENAME).resolve()
    lines = []
    for found in outside:
        entry = found.entry
        if entry.role is ProfileInputRole.DOCUMENT and entry.path.resolve() != root_document:
            lines.append(
                f"extends: {found.path.resolve().as_posix()} is outside the repository. "
                f"{_MOVE_INSIDE}"
            )
            continue
        if entry.label == "triggers":
            key = f"dispatch.triggers: {entry.key}"
        elif entry.role is ProfileInputRole.PACKAGE:
            key = f"dependencies: {entry.key}"
        elif entry.label is not None and _is_service_template_label(entry.label):
            name = entry.label.removeprefix("services.").removesuffix(".template")
            key = f"{entry.label}: {document.raw['services'][name]['template']}"
        else:
            key = entry.key
        if found.link is not None:
            key = f"{key.rstrip('/')}/{found.link}"
        if found.loops:
            lines.append(
                f"{key} leads back into its own tree, so the copy would not end. {_REMOVE_LINK}"
            )
            continue
        if found.unresolvable:
            lines.append(f"{key} does not resolve, so the copy cannot stage it. {_REMOVE_LINK}")
            continue
        # Resolved only here: before Python 3.13 resolve() raises on the looping links above.
        resolved = found.path.resolve().as_posix()
        lines.append(f"{key} resolves to {resolved}, outside the repository. {_MOVE_INSIDE}")
    raise BuildProfileError("\n".join(lines))


def layer_fold_label(layer: Path) -> str:
    """The label a layer file folds under, named by its directory.

    By directory rather than by kind, so a file in a retired layer directory
    keeps the label it always folded under (:data:`~osprey.cli.build_profile_document.RETIRED_TIER_KEY`)
    — a repo that has not moved its files into ``tiers/`` keeps its hash —
    while ``tiers/`` files fold as ``tier``.

    Strict: *layer* must be a layer file, one :func:`~osprey.cli.profile_root.layer_files`
    lists. A path in any other directory raises :class:`KeyError` rather than
    folding under a label it was never given.
    """
    from .build_profile_document import RETIRED_TIER_KEY

    name = layer.parent.name
    return RETIRED_TIER_KEY if name in RETIRED_LAYER_DIRS else LAYER_DIR_KINDS[name]


def _hash_resolved_profile(
    raw: dict[str, Any],
    profile_path: Path,
    *,
    conventions: bool = True,
) -> str:
    """Canonical content hash of a profile dict after ``extends`` resolution.

    Hashes the *resolved* content (canonical JSON, sorted keys) rather than
    file bytes, so comment/ordering churn is invisible while a change in any
    ``extends`` parent is not. The file inputs :func:`profile_inputs` lists —
    the declared sources, convention directories, the named trigger file, the
    layer files and the selected host-variant overlay — are folded in on top by
    :func:`_fold_profile_material`, so a project whose facility data changed
    under an unchanged profile still reads as stale.

    Resolution goes through :func:`resolve_profile_document`, the same call the
    loader makes: the hash can only say honestly whether a built project still
    matches its source if it resolves the *same* document the build resolved.
    That is also what makes a root edit move every render project's hash.

    The excluded-artifact record is folded in as well. It is derived state, not
    profile content, so the canonical JSON cannot see it — yet two renders
    differing only by a ``commands:`` exclusion build different projects, and
    without this they would hash identically and neither would ever read stale.

    What goes in is the profile's declared selection lists, not the *effective*
    post-shadow ones: a bare exclusion of a name the profile also shadows moves
    the hash while rendering byte-identical output, and that over-report is
    accepted on purpose. Subtracting the effective selection would mean
    re-deriving the build's shadow rule inside the hash, and any drift between
    the two would make the hash miss a real divergence — the one failure this
    advisory exists to prevent. Over-reporting costs an idempotent rebuild;
    under-reporting costs a project that silently no longer matches its source,
    so the conservative input is the right one.
    :func:`_warn_shadowed_bare_exclusions` keeps that case loud rather than
    letting an author sit on a no-op exclusion forever.

    ``raw`` is normalized to the canonical field spellings first, so a caller
    that hands over a dict which did not come from
    :func:`~osprey.cli.build_profile_document._read_profile_document` hashes
    the same as one that did — the YAML-surface rename must not move any
    profile's hash. Normalizing before ``extends`` resolution (rather than
    after) keeps the deep merge child-wins across a mixed-spelling chain.
    """
    import hashlib
    import json

    document = resolve_profile_document(raw, profile_path, warn=False)
    canonical = json.dumps(document.raw, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8"))
    _fold_profile_material(digest, profile_inputs(document, conventions=conventions))
    # Sorted so the record's iteration order cannot move a hash; a profile with
    # no exclusions folds nothing and keeps the digest it had before.
    for artifact in sorted(document.excluded_artifacts):
        digest.update(b"exclude:")
        digest.update(artifact.encode("utf-8"))
        digest.update(b"\0")
    return f"sha256:{digest.hexdigest()}"


def compute_preset_hash(preset_name: str) -> str | None:
    """Content hash of a bundled preset as resolved (post-``extends``).

    Stamped into a materialized profile's provenance header (and into
    ``.osprey-manifest.json`` for a build that resolved no profile path), and
    compared when a repo's presets are checked for changes
    (:mod:`osprey.cli.build_profile_updates`). Returns ``None`` when the preset is
    unknown or unreadable — callers treat that as "cannot compare", never as
    drift.

    Convention material is deliberately not folded: bundled presets share one
    package directory, so folding it would make every preset's hash move when
    any other preset's neighbouring directories changed.
    """
    try:
        raw, path = _load_preset_raw(preset_name)
        if "/" in preset_name:
            # A kind-qualified login (`tiers/readonly`) is a layer, not a
            # profile: resolving it would lay it over a `profile.yml` beside it
            # that the package does not have. Its content is its own document.
            import hashlib
            import json

            canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str)
            return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"
        return _hash_resolved_profile(raw, path, conventions=False)
    except Exception:
        return None


def compute_profile_hash(profile_path: Path) -> str | None:
    """Content hash of a repo's own ``profile.yml`` as resolved (post-``extends``).

    Counterpart of :func:`compute_preset_hash` for profile-built repos — the
    drift-fingerprint input, hashed against the profile path the manifest
    recorded. Returns ``None`` when the file is missing or unreadable.

    The host variant is folded in from the deployment root
    (:func:`profile_inputs`) rather than passed by the caller. That is
    deliberate: this one function is what the build stamps and what ``osprey up``/``status`` recompute, and a fingerprint
    whose variant arrived as an argument would be a fingerprint two call sites
    could spell differently — the exact way a stale build goes unnoticed. Read
    off the directory, both sides of the comparison see the same selection, and
    a directory with no ``.env.variant`` (a preset's) folds nothing. A login
    reads it off its deployment root, because the variant reaches its
    render through that root.
    """
    try:
        path = Path(profile_path)
        raw = _read_profile_document(path)
        if not isinstance(raw, dict):
            return None
        return _hash_resolved_profile(raw, path)
    except Exception:
        return None
