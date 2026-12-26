"""``osprey init --revalidate``: take what the bundled presets changed, in place.

A deployment repo is materialized from a preset once, and its files are the
operator's from then on. This module applies what the preset changed since,
with the round-trip writer so every comment the operator kept survives. It
reads the current formats only: the command refuses a repo that ``osprey
upgrade`` has work for before anything here runs.

1. What the presets changed since the repo last took them is applied
   (:mod:`osprey.cli.build_profile_updates`): the delta between the saved copy
   under ``.osprey/preset-base/`` and what the presets produce today, in
   ``profile.yml``, each tier file and ``triggers.yml``, where the file still
   holds the preset's old value. A file no saved copy covers starts from
   today's output while its recorded hash matches; otherwise every ``config:``
   leaf ``profile.yml`` lacks is filled once, and whatever else the file lacks
   or states differently is listed. Each added ``config:`` leaf comes with the
   preset's comment. A saved copy records what the presets produced then, so a
   key retired since is read, not refused.
   The deployment's own selections (the keys the manifest marks
   ``deployment-data`` or ``data-map``) are never written, and neither is
   ``control_system.writes``: the output names each. A change the operator
   overrode is theirs; one to a list compared as a whole, which the operator
   also changed, is listed once, as is a copied application whose bundled
   source changed. An application the preset lists since is copied into
   ``apps/<name>/``. The saved copy is then rewritten to today's output.
2. ``providers.yml`` is completed, never rewritten: every value it states is
   kept, and only the entries and keys OSPREY ships that it lacks, and that
   the saved copy does not hold, are added. One the saved copy holds and the
   file lacks was deleted on purpose. A packaged value the catalog changed
   since, which the file still holds, is listed. With no saved copy and a
   changed catalog, nothing is added: what the file lacks is listed, unless a
   deviation marker claims it absent.
3. ``provenance:`` is restamped with the preset, its hash and the catalog's
   hash.

:func:`name_shipped_shadows` and :func:`shipped_shadow_texts` spell a library
entry the repo ships its own file for as that file's path; ``osprey init`` and
``osprey scaffold`` call them on the files they write.

Every file is read and rewritten in memory before the repo is touched, so a
file that cannot be read leaves the repo as it was. The result is reported as
a unified diff of every file changed.
"""

from __future__ import annotations

import difflib
import io
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import YAMLError

from osprey.profiles.providers import (
    PROVIDERS_FILENAME,
    compute_providers_hash,
    packaged_catalog_path,
)
from osprey.utils.config_writer import _yaml as _ROUND_TRIP
from osprey.utils.workspace import APPS_DIRNAME, PROFILE_FILENAME, TIERS_DIRNAME
from osprey_connectors.errors import BuildProfileError

from .build_profile_document import WRITES_KEY_LEAF
from .build_profile_emit import _drop_key_and_pre_comment
from .build_profile_merge import compute_preset_hash


@dataclass
class RevalidateResult:
    """What one refresh changed, and what it left for the operator."""

    diff: str = ""
    changed: list[str] = field(default_factory=list)
    preset: str | None = None
    """The preset the profile was compared with; ``None`` when none is known."""
    applied: list[str] = field(default_factory=list)
    """Each preset change applied, one line each (``profile.yml: added web_panels: ariel``)."""
    skipped: dict[str, str] = field(default_factory=dict)
    """``config:`` keys a preset change touched that are never written → why."""
    left_for_you: list[str] = field(default_factory=list)
    """Preset changes not applied that the operator may want, one line each: said once."""
    copied_apps: list[str] = field(default_factory=list)
    """The applications a preset lists since the saved copy, copied into ``apps/<name>/``."""
    filled_once: list[str] = field(default_factory=list)
    """Files no saved copy covered, whose preset had moved on: filled once."""
    switched_from: str | None = None
    """The preset ``provenance:`` named, when ``--preset`` moved the profile to another."""
    saved_copy: bool = False
    """Whether the saved copy under ``.osprey/preset-base/`` was written or changed."""
    providers_kept: tuple[str, ...] = ()
    """The operator's own ``providers.yml`` entries carried over."""


#: The tier key, dotted from ``config:``.
_TIER_KEY = f"control_system.{WRITES_KEY_LEAF}"


# ─────────────────────────────────────────────────────────────────────────────
# Files
# ─────────────────────────────────────────────────────────────────────────────


def _snapshot(root: Path) -> dict[str, str]:
    """The text of every file the diff may show, by repo-relative path."""
    from .profile_conventions import PROFILE_TRIGGERS_FILENAME

    texts: dict[str, str] = {}
    candidates = [
        root / PROFILE_FILENAME,
        root / PROVIDERS_FILENAME,
        root / PROFILE_TRIGGERS_FILENAME,
    ]
    for dirname in (TIERS_DIRNAME, APPS_DIRNAME):
        base = root / dirname
        if base.is_dir():
            candidates.extend(p for p in base.rglob("*") if p.is_file())
    for path in candidates:
        if path.is_file():
            try:
                texts[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
    return texts


def _diff(before: dict[str, str], after: dict[str, str]) -> tuple[str, list[str]]:
    """The unified diff from *before* to *after*, and the files it changes."""
    chunks: list[str] = []
    changed: list[str] = []
    for rel in sorted(set(before) | set(after)):
        old_text, new_text = before.get(rel, ""), after.get(rel, "")
        if rel in before and rel in after and old_text == new_text:
            continue
        changed.append(rel)
        chunks.extend(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}" if rel in before else "/dev/null",
                tofile=f"b/{rel}" if rel in after else "/dev/null",
            )
        )
    return "".join(c if c.endswith("\n") else c + "\n" for c in chunks), changed


def _load_text(text: str, rel: str) -> Any:
    """Round-trip load *text*; a parse error names the file."""
    try:
        document = _ROUND_TRIP.load(text)
    except YAMLError as e:
        raise BuildProfileError(f"{rel} is not valid YAML, so nothing was rewritten: {e}") from e
    return document if document is not None else CommentedMap()


def _safe_load(text: str, rel: str) -> Any:
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise BuildProfileError(f"{rel} is not valid YAML, so nothing was rewritten: {e}") from e


def _dump_text(document: Any) -> str:
    """*document* as the round-trip writer every profile edit uses would save it."""
    buffer = io.StringIO()
    _ROUND_TRIP.dump(document, buffer)
    return buffer.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# ── What the preset changed, applied ──
#
# ``osprey init`` saves what the presets produced under ``.osprey/preset-base/``
# (:mod:`osprey.cli.build_profile_updates`). The delta between that saved copy
# and what the presets produce today is what they changed; the operator's files
# are never part of it. Each change is applied where the operator left the
# preset's value alone: an added key, member, named entry or step the file
# lacks is added (a ``config:`` leaf under the preset's own comment), a removed
# or changed one still holding the saved value is removed or updated, and
# anything else is the operator's. Two kinds of ``config:`` leaf are never
# written, because their value is the deployment's: one another block of the
# profile already owns (:func:`_claimed_elsewhere`), and the deployment's own
# selections (:func:`_deployment_data_keys`).
# ─────────────────────────────────────────────────────────────────────────────

#: How the emitted profile opens a section of its ``config:`` block. Recognized
#: rather than re-authored: a copied block that starts with one is a section
#: heading, and a heading wants the blank line above it the emitter gives it.
_SECTION_DIVIDER = "──"

#: The column a ``config:`` block's own keys sit at. Only ever needed for a
#: block the fill CREATES: a mapping built in memory carries no position, and
#: without one every comment copied into it renders flush left, which is the
#: emitted file's section-header convention and reads as a lie inside a block.
_CONFIG_COLUMN = 2

#: The two header lines that name the profile's source in prose. ``--preset``
#: re-points the machine-readable stamp; these say the same thing to a person,
#: and a file whose prose and data disagree is worse than either alone.
_HEADER_PRESET = re.compile(r"(Made from the bundled `)[^`]+(` preset)")
_HEADER_HASH = re.compile(r"(#\s+preset content hash: )\S+")

#: How much deeper than its parent a nested mapping's keys sit. The emitted
#: profile is two-space indented throughout, and a mapping built in memory has
#: to be told the column its keys will render at or every comment written into
#: it lands flush left (:func:`~osprey.utils.config_writer._mapping_column`).
_INDENT_STEP = 2

#: The step left by hand when no preset this OSPREY ships can be read off the profile.
NO_PRESET_STEP = (
    "no preset this OSPREY ships is recorded for this profile, so no key was "
    "filled in; name one: `osprey init --revalidate --preset NAME`"
)


def _comment_text(lines: list[str]) -> str | None:
    """Turn ruamel comment LINES into the text ``anchored_put`` re-renders.

    The two spellings are inverses: a stored line is ``  # prose`` — the
    mapping's indent, a hash, the text — and ``comment=`` takes the text alone
    and writes the indent and hash itself, at the column of the mapping it is
    putting into. So this strips exactly what the writer puts back, which is
    what lets a comment copied out of the emitted preset land at the profile's
    own indentation rather than at the preset's.

    A blank line inside the block survives as a blank line. A line that is a
    bare ``#`` becomes one too: the renderer prefixes ``# `` to every non-empty
    line, so there is no input that produces a lone hash, and a blank separator
    is the honest approximation.

    A block that OPENS with a section divider gets a blank line put back in
    front of it. The emitted profile separates its sections that way, and the
    reader ruamel stores blocks with trims exactly that blank as edge layout —
    so without this a copied section would butt against the key above it and
    the filled file would read less like the emitted one it is copying.

    Args:
        lines: Raw comment lines as ruamel stored them, hash included.

    Returns:
        The block as text, one line per line, or ``None`` when it is empty.
    """
    text: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            stripped = stripped[1:]
            stripped = stripped.removeprefix(" ")
        text.append(stripped)
    while text and not text[-1]:
        text.pop()
    if not any(text):
        return None
    if text[0].startswith(_SECTION_DIVIDER):
        text.insert(0, "")
    return "\n".join(text)


def _trailing_spill(cm: CommentedMap) -> list[str]:
    """The comment lines *cm*'s last entry holds for whatever follows *cm*.

    ruamel parks them on the deepest last node: a map key's trailing slot, or
    — when the last value is a list — the last ITEM's
    (:func:`~osprey.utils.config_writer._deepest_trailing_slot`). The token's
    first line is that node's own end-of-line comment; the rest is the block.
    """
    from osprey.utils.config_writer import _deepest_trailing_slot

    from .build_profile_emit import _comment_block

    found = _deepest_trailing_slot(cm)
    if found is None:
        return []
    owner, last, slot = found
    entry = owner.ca.items.get(last)
    token = entry[slot] if entry and len(entry) > slot else None
    if token is None or not isinstance(getattr(token, "value", None), str):
        return []
    return _comment_block(token.value.partition("\n")[2])


def _leaf_comments(
    cm: CommentedMap, parent_entry: list[Any] | None = None, prefix: str = ""
) -> tuple[dict[str, str], list[str]]:
    """Every leaf of ``cm``, dotted, mapped to the comment block above it.

    The emitted ``config:`` block is written flat — one dotted key per rendered
    leaf — so this is usually one call to
    :func:`~osprey.cli.build_profile_emit._extract_visual`. It recurses anyway
    because a preset may spell a subtree nested (``modules.web_terminals:`` in
    the demo presets is), and the leaves under such a branch are
    addressed by the same dotted keys the comparison reports as lacking.

    A leaf with no comment of its own simply has no entry. The comment above a
    nested BRANCH is not inherited by its leaves: it introduces the branch, and
    copying it onto each leaf beneath would repeat one paragraph a dozen times.

    The second return value is what makes the recursion whole. ruamel parks the
    block introducing a key on the node BEFORE it — and when that predecessor is
    a nested branch or a list, on the deepest last leaf or item inside it, a
    level the parent's own ``_extract_visual`` never looks at. Each level
    therefore hands its caller the lines its last entry holds
    (:func:`_trailing_spill`), and the caller gives them to the next sibling.
    Without it the header of the key that follows a nested branch
    (``execution.execution_method`` after ``modules.web_terminals:``) is lost.

    Args:
        cm: A ``config:`` mapping from an emitted profile.
        parent_entry: The ruamel ``ca`` entry of the key ``cm`` hangs under,
            which is where the block above its FIRST key is stored.
        prefix: Dotted path of ``cm`` itself, for the recursion.

    Returns:
        Dotted key → comment text in the spelling ``anchored_put`` takes, and
        the comment lines ``cm``'s last entry holds for whatever follows ``cm``.
    """
    from .build_profile_emit import _extract_visual

    pre, _eol = _extract_visual(cm, parent_entry)
    comments: dict[str, str] = {}
    keys = list(cm.keys())
    # Lines the previous sibling held for this one, when the parent level could
    # not see them: they were stored inside that sibling's own subtree.
    spill: list[str] = []
    for index, key in enumerate(keys):
        value = cm[key]
        block, spill = spill + pre.get(key, []), []
        if hasattr(value, "items") and len(value):
            nested, spill = _leaf_comments(value, cm.ca.items.get(key), f"{prefix}{key}.")
            comments.update(nested)
        else:
            text = _comment_text(block)
            if text is not None:
                comments[f"{prefix}{key}"] = text
            if index == len(keys) - 1:
                spill = _trailing_spill(cm)
    return comments, spill


def _leaf_values(mapping: Any, prefix: str = "") -> dict[str, Any]:
    """Every leaf of ``mapping``, dotted, mapped to its value.

    The value half of :func:`_leaf_comments`, walked the same way so the two
    agree on what a leaf is. Values come back as plain Python — a ruamel
    container carries the comments of the document it was parsed from, and
    putting one into the profile would drag the preset's layout in with it.
    """
    leaves: dict[str, Any] = {}
    for key, value in mapping.items():
        dotted = f"{prefix}{key}"
        if hasattr(value, "items") and len(value):
            leaves.update(_leaf_values(value, f"{dotted}."))
        else:
            leaves[dotted] = _plain(value)
    return leaves


def _plain(value: Any) -> Any:
    """``value`` with every ruamel container replaced by its plain equivalent."""
    if hasattr(value, "items"):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _deployment_data_keys() -> dict[str, bool]:
    """Config keys whose value is the deployment's own, never the preset's.

    Read off the packaged manifest rather than listed here, because that is
    where the fact is recorded and where ``scripts/check_config_keys.py`` reads
    it. Two marks say it. ``deployment-data: true`` is a selection — who is on
    the roster, which apps are shared, which tier is the default, which tier a
    role gets, how the landing page groups its cards: a preset's value there is
    an example, and writing it into a profile would invent a choice the
    facility never made. ``data-map: true`` is a catalog whose KEYS a facility
    invents — the provider table, the named panel layouts, the render catalog —
    and it implies the first.

    Both are TERMINI for the fill: neither the key nor anything below it is
    ever written.

    Returns:
        Key → whether it is a data map (whose entries, rather than whose value,
        are the deployment's own).
    """
    from .config_cmd import _load_key_manifest

    return {
        key: bool(spec.get("data-map"))
        for key, spec in _load_key_manifest().items()
        if isinstance(spec, dict) and (spec.get("deployment-data") or spec.get("data-map"))
    }


def _claimed_elsewhere(document: Any) -> dict[str, str]:
    """Config leaves whose single home is another block of this same profile.

    A key the preset documents can still be wrong to write here, because the
    profile already states the same fact somewhere the build reads first.
    ``deploy.image_source`` is the shipped case: a build propagates it into the
    rendered config's ``modules.web_terminals.image_source``, and a profile that
    spells that leaf as well gives one fact two homes, which ``osprey validate``
    refuses outright. Filling it in would break the build of every repo that
    carries deploy coordinates.

    A profile whose ``config:`` block ALREADY spells the leaf is not claimed:
    that profile has a two-homes problem the fill did not create, and silently
    treating the key as handled would hide it from the refusal that reports it.

    Returns:
        Dotted config key → the key that owns the fact instead.
    """
    from .build_profile_deploy import IMAGE_SOURCE_CONFIG_KEY, config_image_source_spelling

    deploy = document.get("deploy")
    if not hasattr(deploy, "items"):
        return {}
    if config_image_source_spelling(document.get("config")) is not None:
        return {}
    return {IMAGE_SOURCE_CONFIG_KEY: "deploy.image_source"}


def _skipped_keys(document: Any, lacking: list[str]) -> dict[str, str]:
    """The lacking keys the fill must NOT write, each with the reason.

    Three reasons, each about a key whose absence is correct rather than
    accidental: it is, or sits below, the deployment's own data
    (:func:`_deployment_data_keys`); its fact is stated in another block of
    this profile (:func:`_claimed_elsewhere`); or it is the tier key
    ``control_system.writes``, which a silent root reads as ``never`` and a
    preset never decides for a deployment.
    """
    if not lacking:
        return {}
    owned = _deployment_data_keys()
    claimed = _claimed_elsewhere(document)
    skipped: dict[str, str] = {}
    for key in lacking:
        if key == _TIER_KEY:
            skipped[key] = (
                "a root that does not state it reads as `never`; whether this "
                "deployment allows writes is never filled in from a preset."
            )
            continue
        if key in claimed:
            skipped[key] = f"stated by `{claimed[key]}`. The build writes it here for you."
            continue
        parent = next(
            (prefix for prefix in owned if key == prefix or key.startswith(f"{prefix}.")), None
        )
        if parent is None:
            continue
        if owned[parent] and key != parent:
            skipped[key] = f"below `{parent}`, whose entries are this deployment's own data."
        else:
            skipped[key] = (
                f"`{parent}` is this deployment's own selection; a preset never fills it in."
            )
    return skipped


def _detach_trailing_section(mapping: Any) -> str | None:
    """Take the comment block trailing *mapping*, so an append can land above it.

    ``anchored_put`` does this itself, through
    :func:`~osprey.utils.config_writer._steal_trailing_block`, which splits the
    trailing token at the first line indented less far than the token starts.
    That is the right split when the entry's own inline comment WRAPS — moving
    its continuation lines would tear one comment in half — but it detaches
    NOTHING when the token starts at column 0, which is exactly where a section
    header introducing the next top-level block sits. Left in place, every key
    the fill appends lands under that header and the block it introduces loses
    it.

    So: the careful split first, and when it declines, the whole token — but
    only once the token's first line is known to be blank, which is what says
    the entry has no inline comment of its own and there is nothing to tear.
    """
    from osprey.utils.config_writer import (
        _deepest_trailing_slot,
        _steal_section_comment,
        _steal_trailing_block,
    )

    moved = _steal_trailing_block(mapping)
    if moved is not None:
        return moved
    found = _deepest_trailing_slot(mapping)
    if found is None:
        return None
    owner, last, slot = found
    entry = owner.ca.items.get(last)
    token = entry[slot] if entry else None
    if token is None or str(token.value).partition("\n")[0].strip():
        return None
    return _steal_section_comment(mapping)


def _put_target(config: Any, dotted: str) -> tuple[Any, str]:
    """Which mapping a lacking leaf goes into, and under which key.

    A dotted key is a SPELLING, not a location, but only at the TOP LEVEL of
    ``config:``: that is where the build's applier expands the dots, so
    ``modules.web_terminals.enabled`` beside a ``modules.web_terminals:``
    mapping and ``enabled`` inside it address one rendered leaf. Writing the
    dotted spelling beside a mapping the profile already nests puts one block at
    two depths — the shape ``osprey validate`` refuses outright for
    ``control_system:`` — and leaves the next reader looking in two places for
    one setting. The nested home wins whenever the profile has one.

    INSIDE a nested mapping the same spelling is not a spelling at all: nothing
    expands it, so ``approval: {tools.channel_write: always}`` renders a literal
    key named ``tools.channel_write`` and the runtime reading
    ``approval['tools']`` never sees the value. So the descent stops at the
    deepest mapping that EXISTS, and a remainder that still carries a dot is
    the caller's signal to create the intermediate mappings
    (:func:`_put_leaf`) rather than to write the dots down as a key.

    Args:
        config: The profile's ``config:`` mapping.
        dotted: The lacking leaf's dotted key.

    Returns:
        The deepest existing mapping on the path and the rest of the dotted key.
        A remainder with dots in it means the path runs through mappings that do
        not exist yet — legal as a key only when the mapping is ``config``
        itself.
    """
    container = config
    segments = dotted.split(".")
    while len(segments) > 1:
        for length in range(len(segments) - 1, 0, -1):
            nested = container.get(".".join(segments[:length]))
            if isinstance(nested, CommentedMap) and len(nested):
                container, segments = nested, segments[length:]
                break
        else:
            break
    return container, ".".join(segments)


def _put_leaf(config: Any, dotted: str, value: Any, comment: str | None) -> None:
    """Write one lacking leaf into ``config:``, under the comment it came with.

    Two homes, decided by :func:`_put_target`:

    * The dotted key at the top level of ``config:`` — the emitted profile's own
      flat spelling, and the only place the build expands dots. A branch the
      profile does not mention AT ALL lands this way, one dotted leaf per line,
      which is what the file would have said had it been emitted today.
    * Inside the mapping the profile nests, when it nests one. If the leaf sits
      below intermediate mappings that do not exist yet, they are created here:
      writing the remainder as a dotted key inside a nested mapping would render
      a literal key with dots in its name, which the runtime never reads.

    The created branch is filled BEFORE it is put, so the single
    :func:`~osprey.utils.config_writer.anchored_put` that attaches it sees a
    complete value and can re-anchor the comment block trailing the mapping
    below it — an empty mapping cannot carry that block, and the section header
    it usually is would end up introducing the branch instead of what follows.
    """
    from osprey.utils.config_writer import _attach_section_comment, anchored_put

    container, remainder = _put_target(config, dotted)
    segments = remainder.split(".")
    branch: Any = value
    key = remainder
    if len(segments) > 1 and container is not config:
        column = _mapping_column(container)
        leaf_depth = len(segments) - 1
        for depth in range(leaf_depth, 0, -1):
            nested = CommentedMap()
            nested.lc.col = column + _INDENT_STEP * depth
            # Only the LEAF carries the preset's prose: the mappings above it
            # are the fill's own scaffolding, which the preset documents no
            # comment for.
            anchored_put(
                nested, segments[depth], branch, comment=comment if depth == leaf_depth else None
            )
            branch = nested
        key, comment = segments[0], None
    # The block trailing the target introduces whatever comes AFTER it, so it
    # has to end up below the append rather than above it.
    moved = _detach_trailing_section(container)
    anchored_put(container, key, branch, comment=comment)
    if moved:
        _attach_section_comment(container, moved)


def _mapping_column(mapping: Any) -> int:
    """The column *mapping*'s keys sit at, or the ``config:`` block's default."""
    column = getattr(getattr(mapping, "lc", None), "col", None)
    return column if isinstance(column, int) else _CONFIG_COLUMN


def _restamp_header(text: str, preset: str, preset_hash: str) -> str:
    """Re-point the emitted header's two preset lines at what the stamp now says.

    ``--preset`` moves ``provenance:``; the header says the same thing in prose,
    and a file whose prose and data disagree sends its next reader to the wrong
    preset. Only the leading comment block is touched, and only the two lines
    that name the preset and its hash — the emitting VERSION stays as it was,
    because that line is history and history did not change.
    """
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.startswith("#"):
            break
        line = _HEADER_PRESET.sub(lambda m: m.group(1) + preset + m.group(2), line)
        lines[index] = _HEADER_HASH.sub(lambda m: m.group(1) + preset_hash, line)
    return "".join(lines)


def _restamp_tier(text: str, item: Any) -> str:
    """The tier *text* with its recorded hash brought to the installed tier's.

    The hash is replaced where it stands, in ``provenance:`` and in the header
    line that says the same in prose, so nothing else in the file moves. A
    stamp that is not a hash OSPREY wrote is set through the document instead.
    """
    if item.recorded_hash.startswith("sha256:") and item.recorded_hash in text:
        return text.replace(item.recorded_hash, item.installed_hash)
    document = _load_text(text, item.rel)
    document["provenance"]["preset_hash"] = item.installed_hash
    return _dump_text(document)


def _resolve_preset(document: Any, preset: str | None, profile_path: Path) -> str | None:
    """Which preset this profile is filled from, or ``None`` when none is known.

    ``--preset`` is the operator saying it, and outranks ``provenance.preset``,
    which is what ``osprey init`` recorded.

    ``--preset`` does not fall through: a preset the operator named and this
    OSPREY does not ship — or a login, which is no deployment — is a
    refusal, not a reason to quietly fill from something else. A recorded
    preset this OSPREY does not ship is no answer: the caller leaves the fill
    for a run that names one.

    Args:
        document: The raw profile document.
        preset: The ``--preset`` value, if given.
        profile_path: Named in the refusal, so an operator knows which file.

    Returns:
        A bundled preset name in the on-disk spelling, or ``None``.

    Raises:
        BuildProfileError: ``--preset`` names a login, or a preset this
            installation does not ship.
    """
    from .build_profile_presets import (
        _normalize_preset_name,
        layer_preset_refusal,
        list_presets,
    )

    if preset:
        refusal = layer_preset_refusal(preset)
        if refusal is not None:
            raise BuildProfileError(f"{refusal}. Nothing was written to {profile_path}.")
        known = list_presets()
        if _normalize_preset_name(preset) in known:
            return _normalize_preset_name(preset)
        raise BuildProfileError(
            f"--preset names preset {preset!r}, which this OSPREY does not ship. "
            f"Nothing was written.\n\nBundled presets: {', '.join(known)}"
        )

    known = list_presets()
    provenance = document.get("provenance")
    recorded = provenance.get("preset") if hasattr(provenance, "get") else None
    if recorded and _normalize_preset_name(str(recorded)) in known:
        return _normalize_preset_name(str(recorded))
    return None


def _refresh_provenance_comment(document: CommentedMap) -> None:
    """Replace the comment OSPREY emitted above ``provenance:`` with today's.

    The block is OSPREY's own text, not the operator's — recognized by its first
    line — so a profile emitted by an earlier release reads like one emitted by
    this one once it is brought up to date. A block the operator wrote is kept.
    ruamel stores the block on the trailing slot of the node before
    ``provenance:``.
    """
    from osprey.utils.config_writer import _deepest_trailing_slot

    from .build_profile_emit import _PROVENANCE_COMMENT

    keys = list(document.keys())
    index = keys.index("provenance")
    if index == 0:
        return
    previous = keys[index - 1]
    value = document[previous]
    found = (
        _deepest_trailing_slot(value)
        if isinstance(value, (CommentedMap, CommentedSeq)) and len(value)
        else None
    ) or (document, previous, 2)
    owner, last, slot = found
    entry = owner.ca.items.get(last)
    token = entry[slot] if entry and len(entry) > slot else None
    if token is None or not isinstance(getattr(token, "value", None), str):
        return
    lines = token.value.split("\n")
    end = len(lines)
    while end > 1 and not lines[end - 1].strip():
        end -= 1
    start = end
    while start > 1 and lines[start - 1].lstrip().startswith("#"):
        start -= 1
    if start == end or lines[start].strip() != _PROVENANCE_COMMENT[0]:
        return
    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    lines[start:end] = [indent + line for line in _PROVENANCE_COMMENT]
    token.value = "\n".join(lines)


def _stamp_provenance(document: Any, preset: str, preset_hash: str, providers_hash: str) -> None:
    """Record what the profile now carries: the preset, its hash, the catalog's.

    Written after the fill rather than before, because that is what makes it
    true: the profile spells every key the preset documents, so the stamp the
    emitter would have written is the honest one. A ``deviation_marker:`` key is
    dropped: what it says was read when ``providers.yml`` was planned
    (:func:`_legacy_claims`), and the saved copy answers from here on. The
    comment OSPREY emitted above the block is brought up to date
    (:func:`_refresh_provenance_comment`).
    """
    from osprey.utils.config_writer import anchored_put

    from .build_profile_emit import _PROVENANCE_COMMENT
    from .build_profile_load import RETIRED_PROVENANCE_KEY

    stamps = {
        "preset": preset,
        "preset_hash": preset_hash,
        "providers_hash": providers_hash,
    }
    block = document.get("provenance")
    if not isinstance(block, CommentedMap):
        block = CommentedMap()
        for key, value in stamps.items():
            block[key] = value
        anchored_put(
            document, "provenance", block, comment=_comment_text(list(_PROVENANCE_COMMENT))
        )
        return
    _refresh_provenance_comment(document)
    for key, value in stamps.items():
        block[key] = value
    block.pop(RETIRED_PROVENANCE_KEY, None)


def _stated_tier_word(config: Any) -> Any:
    """The ``control_system.writes`` value *config* states, in any spelling; ``None`` when silent."""
    if not hasattr(config, "items"):
        return None
    return _leaf_values(config).get(_TIER_KEY)


def _tier_drift_note(stated: Any, preset: str, preset_word: Any) -> str:
    """Why the apply leaves a stated tier word alone."""
    shipped = f"`{preset_word}`" if preset_word is not None else "no value"
    return (
        f"this profile states `{stated}` and preset `{preset}` ships {shipped}; a preset "
        "never decides whether this deployment allows writes, so it is kept."
    )


@dataclass
class _Applied:
    """What applying one file's preset changes did, and what it left alone."""

    applied: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    left: list[str] = field(default_factory=list)


def _config_home(config: Any, dotted: str) -> tuple[Any, str] | None:
    """Where *config* spells the leaf *dotted*: in which mapping, under which key.

    Any split between dotted and nested addresses the same leaf, so every cut
    is tried, the longest dotted head first.
    """
    trail = _config_trail(config, dotted)
    return trail[-1] if trail else None


def _config_trail(config: Any, dotted: str) -> list[tuple[Any, str]] | None:
    """Every mapping *config* spells the leaf *dotted* through, outermost first, each with its key."""
    if not isinstance(config, dict):
        return None
    segments = dotted.split(".")
    for cut in range(len(segments), 0, -1):
        head = ".".join(segments[:cut])
        if head not in config:
            continue
        if cut == len(segments):
            return [(config, head)]
        below = _config_trail(config[head], ".".join(segments[cut:]))
        if below is not None:
            return [(config, head), *below]
    return None


def _step_index(container: Any, step: Any) -> Any:
    """Where *step* sits in *container*, or ``None`` when it is not there."""
    from .build_profile_updates import Entry, Member

    if isinstance(step, Entry) and isinstance(container, list):
        return next(
            (
                index
                for index, item in enumerate(container)
                if isinstance(item, dict) and item.get("name") == step.name
            ),
            None,
        )
    if isinstance(step, Member) and isinstance(container, list):
        return next((index for index, item in enumerate(container) if item == step.value), None)
    if isinstance(step, str) and isinstance(container, dict) and step in container:
        return step
    return None


def _find_node(document: Any, path: tuple[Any, ...]) -> tuple[Any, Any] | None:
    """The container holding the node at flattened *path*, and its key or index."""
    trail = _node_trail(document, path)
    return trail[-1] if trail else None


def _node_trail(document: Any, path: tuple[Any, ...]) -> list[tuple[Any, Any]] | None:
    """Every container down to the node at flattened *path*, outermost first, each with its key."""
    steps = list(path)
    if steps[0] == "config" and len(steps) > 1:
        found = _config_trail(document.get("config"), steps[1])
        if found is None:
            return None
        trail: list[tuple[Any, Any]] = list(found)
        steps = steps[2:]
    else:
        key = _step_index(document, steps.pop(0))
        if key is None:
            return None
        trail = [(document, key)]
    for step in steps:
        container, key = trail[-1]
        container = container[key]
        key = _step_index(container, step)
        if key is None:
            return None
        trail.append((container, key))
    return trail


def _preset_value(document: Any, path: tuple[Any, ...]) -> Any:
    """The value at flattened *path* in the plain *document* the preset produces."""
    from .build_profile_resolve import _dotted_leaves
    from .build_profile_updates import Entry, Member

    if path[0] == "config" and len(path) > 1:
        leaves = {".".join(p): v for p, v in _dotted_leaves(dict(document["config"]))}
        node, rest = leaves[path[1]], path[2:]
    else:
        node, rest = document[path[0]], path[1:]
    for step in rest:
        if isinstance(step, Entry):
            node = next(item for item in node if item.get("name") == step.name)
        elif isinstance(step, Member):
            node = step.value
        else:
            node = node[step]
    return node


def _wrap(steps: tuple[Any, ...], value: Any) -> Any:
    """*value* nested under *steps*, for a node whose parents the file lacks."""
    from .build_profile_updates import Entry, Member

    if not steps:
        return value
    head, rest = steps[0], steps[1:]
    if isinstance(head, Member):
        return [head.value]
    if isinstance(head, Entry):
        return [{"name": head.name, **_wrap(rest, value)} if rest else value]
    return {head: _wrap(rest, value)}


def _insert_position(container: list[Any], name: str, order: list[str]) -> int:
    """Where a new step *name* goes in *container*: after the step before it in *order*."""
    before = order[: order.index(name)] if name in order else []
    for previous in reversed(before):
        index = _step_index(container, _entry(previous))
        if index is not None:
            return int(index) + 1
    return 0


def _entry(name: str) -> Any:
    from .build_profile_updates import Entry

    return Entry(name)


def _add_node(
    document: Any, path: tuple[Any, ...], value: Any, today: Any, comment: str | None
) -> bool:
    """Add the node at *path*, creating the parents the file lacks. ``False`` on a shape clash."""
    from osprey.utils.config_writer import _to_commented, anchored_append, anchored_put

    from .build_profile_updates import ORDER, Entry, Member

    if path[0] == "config" and len(path) > 1:
        config = document.get("config")
        if not isinstance(config, CommentedMap):
            config = CommentedMap()
            # A mapping built here carries no position, and a comment written
            # into one renders at column 0: the emitted file's section-header
            # convention, inside a block where it means nothing.
            config.lc.col = _CONFIG_COLUMN
            anchored_put(document, "config", config)
        home = _config_home(config, path[1])
        if home is None:
            _put_leaf(config, path[1], _wrap(path[2:], value), comment if len(path) == 2 else None)
            return True
        container, rest, prefix = home[0][home[1]], path[2:], path[:2]
    elif path[0] not in document:
        anchored_put(document, path[0], _to_commented(_wrap(path[1:], value)))
        return True
    else:
        container, rest, prefix = document[path[0]], path[1:], path[:1]
    for depth, step in enumerate(rest):
        index = _step_index(container, step)
        if index is not None:
            container = container[index]
            continue
        remaining = rest[depth + 1 :]
        if isinstance(step, str):
            if not isinstance(container, dict):
                return False
            anchored_put(container, step, _to_commented(_wrap(remaining, value)))
            return True
        if not isinstance(container, list):
            return False
        if isinstance(step, Member):
            item: Any = step.value
        else:
            item = {"name": step.name, **_wrap(remaining, value)} if remaining else value
        order_path = (*prefix, *rest[:depth], ORDER)
        if isinstance(step, Entry) and prefix[0] == "lifecycle":
            names = [entry.get("name") for entry in _preset_value(today, order_path[:-1])]
            container.insert(_insert_position(container, step.name, names), _to_commented(item))
        else:
            anchored_append(container, item)
        return True
    return False


def _remove_node(document: Any, path: tuple[Any, ...]) -> bool:
    """Remove the node at *path*; ``False`` when the file does not hold it.

    A ``config:`` leaf spelled nested goes with every mapping that held nothing
    else: those are the leaf's spelling, and left behind empty they would read
    as a key of their own. Any other list or mapping the removal empties stays,
    written ``[]`` or ``{}``.
    """
    from .build_profile_emit import _append_trailing

    trail = _node_trail(document, path)
    if trail is None:
        return False
    depth = len(trail) - 1
    if path[0] == "config" and len(path) == 2:
        while depth and len(trail[depth][0]) == 1:
            depth -= 1
    container, key = trail[depth]
    if isinstance(container, (CommentedMap, CommentedSeq)):
        orphaned = _drop_key_and_pre_comment(container, key)
    else:
        orphaned = None
        del container[key]
    if not len(container) and isinstance(container, (CommentedMap, CommentedSeq)):
        # An empty block collection is dumped as `{}` or `[]` after whatever
        # comment its key is later handed, at column 0: not YAML.
        container.fa.set_flow_style()
        if container is not document:
            holder, held = trail[depth - 1] if depth else (document, path[0])
            entry = holder.ca.items.get(held)
            if entry and not entry[3]:
                # The comment that stood above the first member, now none: left
                # an empty list, it pads the `[]` and eats the line's end.
                entry[3] = None
            if orphaned is not None:
                # The block introducing whatever follows the emptied collection.
                _append_trailing(holder, held, orphaned)
    return True


def _set_node(document: Any, path: tuple[Any, ...], value: Any) -> bool:
    """Replace the value at *path*; ``False`` when the file does not hold it."""
    from osprey.utils.config_writer import _to_commented, anchored_put

    found = _find_node(document, path)
    if found is None:
        return False
    container, key = found
    if isinstance(container, CommentedMap):
        anchored_put(container, key, _to_commented(value))
    else:
        container[key] = _to_commented(value)
    return True


def _reorder(document: Any, path: tuple[Any, ...], order: tuple[str, ...]) -> bool:
    """Put the list at *path* in *order*; ``False`` when it holds a member *order* lacks."""
    found = _find_node(document, path)
    if found is None:
        return False
    container, key = found
    items = container[key]
    names = [item.get("name") if isinstance(item, dict) else item for item in items]
    if not set(names) <= set(order):
        return False
    ranked = sorted(zip(names, list(items), strict=True), key=lambda pair: order.index(pair[0]))
    items[:] = [item for _name, item in ranked]
    return True


def _flat_document(document: Any) -> dict[tuple[Any, ...], Any]:
    """*document* in the normalised form, without the keys a repo writes for itself."""
    from .build_profile_updates import _strip, flatten

    return flatten(_strip(_plain(document)))


def _apply_preset_changes(
    document: Any,
    item: Any,
    start: dict[str, Any],
    preset: str,
    *,
    elsewhere: Iterable[dict[tuple[Any, ...], Any]] = (),
    comments: dict[str, str] | None = None,
    skips: dict[str, str] | None = None,
    fill: bool = False,
    switched: bool = False,
) -> _Applied:
    """Apply what the preset changed from *start* to today, where *document* left it alone.

    Args:
        document: The operator's file, round-trip loaded; edited in place.
        item: Its :class:`~osprey.cli.build_profile_updates.CoveredFile`.
        start: What the delta is taken from: the saved copy, as a rule.
        preset: The preset's name, for the notes.
        elsewhere: Other files whose keys count as present: a key moved from
            ``profile.yml`` into a tier is not added back.
        comments: The preset's comment for each ``config:`` leaf, dotted.
        skips: The ``config:`` leaves never written, each with the reason.
        fill: Whether nothing records what the preset said (*start* is then
            empty). Only a ``config:`` leaf ``profile.yml`` lacks is written;
            whatever else the file lacks or states differently goes to
            :attr:`_Applied.left` (:func:`_unrecorded`).
        switched: With *fill*, whether that is because the repo has a saved
            copy of another preset: the listed lines then name no missing one.
    """
    from .build_profile_updates import (
        flatten,
        prefixes,
        preset_delta,
        render_path,
        subtree,
    )

    done = _Applied()
    changes = preset_delta(start, item.today)
    if not changes:
        return done
    user = _flat_document(document)
    present = prefixes([*user, *(p for flat in elsewhere for p in flat)])
    had = prefixes(flatten(start))
    for change in changes:
        path, kind = change.path, change.kind
        dotted = path[1] if path[0] == "config" and len(path) > 1 else None
        if dotted is not None and (dotted == _TIER_KEY or dotted.startswith(f"{_TIER_KEY}.")):
            note = _tier_key_note(document, change, preset, skips)
            if note is not None:
                done.skipped[_TIER_KEY] = note
            continue
        here = subtree(user, path)
        if fill and (dotted is None or path in present or item.rel != PROFILE_FILENAME):
            # Nothing says the preset added what the file lacks here: a panel
            # or a list member missing from it is as likely one the operator
            # removed. Only the `config:` keys of profile.yml are filled; the
            # rest is said, not written.
            if dotted is None or skips is None or dotted not in skips:
                done.left.extend(_unrecorded(item, change, user, present, preset, switched))
            continue
        if kind == "added":
            if path in present:
                # The file has the node already: what it lacks below it is added.
                nodes = _lacking_nodes(path, change.new, present)
            elif any(
                path[:cut] in had and path[:cut] not in present for cut in range(1, len(path))
            ):
                # A parent the saved copy had and the file lacks: deleted on purpose.
                continue
            else:
                nodes = [path]
        elif here == change.old:
            nodes = [path]
        else:
            if kind == "changed" and here and here != change.new and _opaque(change):
                done.left.append(
                    f"{item.rel}: {render_path(path)}: the preset now has {_brief(change.new)} "
                    f"(it had {_brief(change.old)}); yours is {_brief(here)}"
                )
            continue
        if dotted is not None and skips is not None and dotted in skips:
            done.skipped[dotted] = skips[dotted]
            continue
        for node in nodes:
            _apply_one(document, item, node, kind, comments, done)
    return done


def _unrecorded(
    item: Any,
    change: Any,
    user: dict[tuple[Any, ...], Any],
    present: set[tuple[Any, ...]],
    preset: str,
    switched: bool = False,
) -> list[str]:
    """What the preset has at *change* that the file lacks or states differently, a line each.

    For a file no saved copy covers: the preset's change and the operator's
    own look the same, so neither is assumed. A value ``profile.yml`` states
    under ``config:`` is not listed: the fill keeps those as the operator's.
    With *switched* the saved copy is of the preset the repo followed before,
    and the lines do not say there is none.
    """
    from .build_profile_updates import ORDER, Member, render_path
    from .profile_conventions import library_entry_shadow

    kept = item.rel == PROFILE_FILENAME and change.path[0] == "config"
    differs = "" if switched else " (no saved copy says which of the two changed)"
    lacks = "" if switched else "no saved copy says which of the two changed, so "
    lines: list[str] = []
    listed: list[tuple[Any, ...]] = []
    for rel, value in change.new.items():
        full = (*change.path, *rel)
        if full[-1] == ORDER:
            continue
        node = next(
            (
                full[:cut]
                for cut in range(len(change.path), len(full) + 1)
                if full[:cut] not in present
            ),
            None,
        )
        if node is not None and len(node) == 2 and isinstance(node[1], Member):
            # The repo's own file under a library name is listed by its path.
            shadow = library_entry_shadow(str(node[0]), node[1].value)
            if shadow is not None and (node[0], Member(shadow)) in present:
                continue
        if node is None:
            if not kept and full in user and user[full] != value:
                lines.append(
                    f"{item.rel}: {render_path(full)}: the {preset} preset has "
                    f"{_brief({(): value})}; yours is {_brief({(): user[full]})}{differs}"
                )
        elif node not in listed:
            listed.append(node)
            lines.append(
                f"{item.rel}: {render_path(node)}: the {preset} preset has it and this file "
                f"does not; {lacks}add it by hand if you want it"
            )
    return lines


def _tier_key_note(
    document: Any, change: Any, preset: str, skips: dict[str, str] | None
) -> str | None:
    """Why a preset change to ``control_system.writes`` is not applied, or ``None`` to say nothing."""
    stated = _stated_tier_word(document.get("config"))
    shipped = change.new.get(())
    if stated is None:
        return (skips or {}).get(_TIER_KEY) or (
            "a root that does not state it reads as `never`; whether this "
            "deployment allows writes is never filled in from a preset."
        )
    return _tier_drift_note(stated, preset, shipped) if stated != shipped else None


def _lacking_nodes(
    path: tuple[Any, ...], new: dict[tuple[Any, ...], Any], present: set[tuple[Any, ...]]
) -> list[tuple[Any, ...]]:
    """The shallowest nodes below *path* that *new* has and the file lacks."""
    nodes: list[tuple[Any, ...]] = []
    for rel in new:
        full = (*path, *rel)
        node = next(
            (
                full[:cut]
                for cut in range(len(path) + 1, len(full) + 1)
                if full[:cut] not in present
            ),
            None,
        )
        if node is not None and node not in nodes:
            nodes.append(node)
    return nodes


def _apply_one(
    document: Any,
    item: Any,
    node: tuple[Any, ...],
    kind: str,
    comments: dict[str, str] | None,
    done: _Applied,
) -> None:
    """Apply one preset change at *node* to *document*, and record it in *done*."""
    from .build_profile_updates import ORDER, render_path

    dotted = node[1] if node[0] == "config" and len(node) == 2 else None
    if node[-1] == ORDER:
        order = tuple(
            str(entry.get("name")) if isinstance(entry, dict) else str(entry)
            for entry in _preset_value(item.today, node[:-1])
        )
        ok, verb = _reorder(document, node[:-1], order), "reordered"
    elif kind == "added":
        comment = (comments or {}).get(dotted) if dotted else None
        ok = _add_node(document, node, _preset_value(item.today, node), item.today, comment)
        verb = "added"
    elif kind == "removed":
        ok, verb = _remove_node(document, node), "removed"
    else:
        ok, verb = _set_node(document, node, _preset_value(item.today, node)), "updated"
    subject = render_path(node[:-1] if node[-1] == ORDER else node)
    if ok:
        done.applied.append(f"{item.rel}: {verb} {subject}")
    else:
        done.left.append(
            f"{item.rel}: {subject}: the preset {kind} it, and this file's shape there "
            f"differs from the preset's; change it by hand if you want it"
        )


def _opaque(change: Any) -> bool:
    """Whether *change* is to a list compared as one value (not by member or name)."""
    return isinstance(change.old.get(()), list) or isinstance(change.new.get(()), list)


def _brief(subtree: dict[tuple[Any, ...], Any]) -> str:
    """One side of a change, short enough for one line."""
    value = subtree.get(()) if set(subtree) == {()} else {str(k): v for k, v in subtree.items()}
    text = json.dumps(value, default=str)
    return text if len(text) <= 80 else text[:77] + "..."


# ─────────────────────────────────────────────────────────────────────────────
# A library entry the repo ships its own file for
# ─────────────────────────────────────────────────────────────────────────────


def _owns_lists(text: str, rel: str) -> bool:
    """Whether the login file *text* says ``lists: own``."""
    data = _safe_load(text, rel)
    return isinstance(data, dict) and data.get("lists") == "own"


def _own_list_logins(root: Path) -> list[str]:
    """The ``tiers/<name>.yml`` files of *root* that say ``lists: own``, repo-relative."""
    tiers_dir = root / TIERS_DIRNAME
    if not tiers_dir.is_dir():
        return []
    return [
        f"{TIERS_DIRNAME}/{path.name}"
        for path in sorted(tiers_dir.glob("*.yml"))
        if _owns_lists(path.read_text(encoding="utf-8"), f"{TIERS_DIRNAME}/{path.name}")
    ]


def name_shipped_shadows(root: Path) -> list[str]:
    """Name every library-named file the repo at *root* ships by its path, in place.

    ``osprey init`` seeds the deployment's own copy of the facility description
    beside a profile that selects the library rule by its bare name; this is
    what makes the profile, and every ``lists: own`` login, select the copy
    instead.

    Args:
        root: The repo root; holds ``profile.yml`` and maybe ``tiers/``.

    Returns:
        The files rewritten, repo-relative.
    """
    from .profile_conventions import unselected_convention_artifacts

    shipped = unselected_convention_artifacts(root, frozenset())
    if not shipped:
        return []
    rels = [PROFILE_FILENAME, *_own_list_logins(root)]
    changed: list[str] = []
    for rel in rels:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        rewritten = _rewrite_shadow_lines(text, rel, shipped)
        if rewritten != text:
            path.write_text(rewritten, encoding="utf-8")
            changed.append(rel)
    return changed


def shipped_shadow_texts(root: Path, texts: dict[str, str]) -> dict[str, str]:
    """*texts* (repo-relative path → YAML) as :func:`name_shipped_shadows` leaves them in *root*."""
    from .profile_conventions import unselected_convention_artifacts

    shipped = unselected_convention_artifacts(root, frozenset())
    if not shipped:
        return dict(texts)
    return {rel: _rewrite_shadow_lines(text, rel, shipped) for rel, text in texts.items()}


def _rewrite_shadow_lines(text: str, rel: str, shipped: list[str]) -> str:
    """*text* with each bare entry the repo ships a file for spelled as its path.

    Edited line by line rather than re-dumped, so a file ``osprey init`` just
    emitted changes in those entries and nowhere else: the round-trip writer
    does not keep every scalar's spelling (an empty value comes back ``null``).
    A line comment keeps its column where the longer entry leaves room.
    """
    from .profile_conventions import SELECTED_CONVENTION_SOURCES, library_entry_shadow

    document = _load_text(text, rel)
    if not isinstance(document, CommentedMap):
        return text
    lines = text.splitlines(keepends=True)
    shipped_set = set(shipped)
    for field_name in SELECTED_CONVENTION_SOURCES:
        seq = document.get(field_name)
        if not isinstance(seq, CommentedSeq) or seq.fa.flow_style():
            continue
        for index, entry in enumerate(seq):
            path = library_entry_shadow(field_name, entry)
            if path is None or path not in shipped_set or path in seq:
                continue
            line_no, column = seq.lc.item(index)
            line = lines[line_no]
            if line[column : column + len(entry)] != entry:
                continue
            rest = line[column + len(entry) :]
            pad = len(rest) - len(rest.lstrip(" "))
            grow = len(path) - len(entry)
            if rest.lstrip(" ").startswith("#") and pad > grow:
                rest = rest[grow:]
            lines[line_no] = line[:column] + path + rest
    return "".join(lines)


def _config_comments(text: str) -> dict[str, str]:
    """The comment above each ``config:`` leaf of an emitted file, dotted."""
    from ruamel.yaml import YAML

    reference = YAML().load(text)
    config = reference.get("config") if isinstance(reference, CommentedMap) else None
    if not isinstance(config, CommentedMap):
        return {}
    return _leaf_comments(config, reference.ca.items.get("config"))[0]


def _apply_presets(
    root: Path,
    document: CommentedMap,
    preset: str | None,
    writes: dict[str, str],
    result: RevalidateResult,
) -> tuple[Any, list[Any], dict[str, tuple[str, str]]]:
    """Apply what the presets changed since the saved copy, to every covered file.

    ``profile.yml`` is edited in *document*; a tier file or ``triggers.yml``
    that changes is put in *writes*. What is applied, skipped and left alone
    goes into *result*.

    An application the preset's change adds to ``profile.yml`` and the preset
    bundles is named in :attr:`RevalidateResult.copied_apps`, for the caller
    to copy; where the repo has a directory of that name already, the
    directory is the operator's and is left as it is.

    Returns:
        The ``providers.yml`` plan, and the covered files and the copied
        applications' digests (what the saved copy is rewritten from), those
        of the applications to copy among them.

    Raises:
        BuildProfileError: A covered file does not parse, a preset will not
            emit, ``providers.yml`` does not parse, or a file of the saved
            copy or an application sidecar cannot be read.
    """
    from .build_profile_presets import _normalize_preset_name
    from .build_profile_updates import (
        PresetRecordError,
        _bundled_app_digests,
        changed_apps,
        covered_files,
        read_saved_copy,
        starting_point,
    )

    covered = covered_files(root, preset=preset)
    try:
        saved = read_saved_copy(root)
        digests = _bundled_app_digests(root)
    except PresetRecordError as e:
        # Still a refusal: read as if there were no saved copy, every edit the
        # operator made would be taken for the preset's own.
        raise BuildProfileError(f"{e}\n{e.repair}") from e
    stamp = document.get("provenance")
    recorded = (
        _normalize_preset_name(str(stamp.get("preset") or "")) if isinstance(stamp, dict) else ""
    )
    tiers = {
        item.rel: _flat_document(
            _safe_load((root / item.rel).read_text(encoding="utf-8"), item.rel)
        )
        for item in covered
        if item.rel.startswith(f"{TIERS_DIRNAME}/")
    }
    plan = None
    for item in covered:
        start, filled = starting_point(item, saved)
        switched = False
        if filled and item.rel == PROFILE_FILENAME and recorded and recorded != preset:
            # Filled the same way, for another reason: no saved copy is of this preset.
            result.switched_from = recorded
            switched = bool(saved)
        elif filled and item.rel == PROFILE_FILENAME:
            result.filled_once.append(item.rel)
        if item.rel == PROVIDERS_FILENAME:
            plan = _plan_providers(root, item, start, result, fill=filled, document=document)
            continue
        if item.rel == PROFILE_FILENAME:
            target: Any = document
            label = preset or ""
            source = _reference_text(root, item, document, preset)
            leaves = [
                path[1]
                for path in (*_flat_document(start), *_flat_document(item.today))
                if path[0] == "config" and len(path) > 1
            ]
            skips = _skipped_keys(document, leaves)
        else:
            text = (root / item.rel).read_text(encoding="utf-8")
            target = _load_text(text, item.rel)
            # The trigger set is the profile's preset's; a tier has a source of its own.
            is_tier = item.rel.startswith(f"{TIERS_DIRNAME}/")
            label = item.key.removesuffix(".yml") if is_tier else preset or ""
            source = _reference_text(root, item, document, None)
            skips = None
        listed = set(_listed_apps(document)) if item.rel == PROFILE_FILENAME else set()
        done = _apply_preset_changes(
            target,
            item,
            start,
            label,
            # The one-time fill compares with profile.yml alone.
            elsewhere=list(tiers.values()) if item.rel == PROFILE_FILENAME and not filled else [],
            comments=_config_comments(source) if source else None,
            skips=skips,
            fill=filled,
            switched=switched,
        )
        result.applied.extend(done.applied)
        result.skipped.update(done.skipped)
        result.left_for_you.extend(done.left)
        if item.rel == PROFILE_FILENAME and preset:
            _plan_app_copies(root, preset, set(_listed_apps(document)) - listed, digests, result)
        if done.applied and item.rel != PROFILE_FILENAME:
            writes[item.rel] = _dump_text(target)
        if item.rel.startswith(f"{TIERS_DIRNAME}/") and item.recorded_hash != item.installed_hash:
            # The saved copy written below records today's tier, so the tier's
            # own stamp says the same: without it, a repo that later loses its
            # saved copy reads as holding a tier older than the installed one.
            writes[item.rel] = _restamp_tier(writes.get(item.rel, text), item)
    for name in changed_apps(root, saved, digests=digests):
        result.left_for_you.append(
            f"{APPS_DIRNAME}/{name}/: the preset's copy of this application has changed since "
            f"you copied it; compare the two and take what you want by hand"
        )
    if plan is None:
        plan = _plan_providers(root, None, {}, result)
    return plan, covered, digests


def _plan_app_copies(
    root: Path,
    preset: str,
    added: set[str],
    digests: dict[str, tuple[str, str]],
    result: RevalidateResult,
) -> None:
    """Plan the copy of each application in *added* that *preset* bundles.

    *added* is what this run added to ``profile.yml``'s ``apps:`` block:
    without its directory the profile names an application the repo does not
    hold. Each one to copy goes into :attr:`RevalidateResult.copied_apps` and,
    with the digest its sidecar will record, into *digests*. A directory of
    that name the repo has already is the operator's: it is kept, and said.
    """
    from .build_profile_updates import app_tree_digest, bundled_app_dir

    for name in sorted(added):
        bundled = bundled_app_dir(preset, name)
        if not bundled.is_dir():
            continue
        if (root / APPS_DIRNAME / name).exists():
            result.left_for_you.append(
                f"{APPS_DIRNAME}/{name}/: the {preset} preset now lists this application, "
                f"and this repo has a directory of that name already, which was kept; "
                f"compare the two and take what you want by hand"
            )
            continue
        result.copied_apps.append(name)
        result.applied.append(f"{APPS_DIRNAME}/{name}/: copied from the {preset} preset")
        digest = app_tree_digest(bundled)
        digests[name] = (digest, digest)


def _listed_apps(document: Any) -> list[str]:
    """The applications *document*'s ``apps:`` block lists, by name."""
    apps = document.get(APPS_DIRNAME) if isinstance(document, dict) else None
    return [str(name) for name in apps] if isinstance(apps, dict) else []


def _reference_text(root: Path, item: Any, document: Any, preset: str | None) -> str | None:
    """The emitted text *item*'s preset output comes from, comments and all."""
    from .build_profile_emit import emit_layer_delta_yaml, materialized_profile_text

    profile_name = str(document.get("name") or root.name)
    if item.rel == PROFILE_FILENAME and preset:
        return materialized_profile_text(
            preset, project_name=str(document.get("project_name") or ""), profile_name=profile_name
        )
    if item.rel.startswith(f"{TIERS_DIRNAME}/"):
        return emit_layer_delta_yaml(
            preset_name=item.key.removesuffix(".yml"),
            profile_name=profile_name,
            profile_filename=item.rel,
        )
    return None


def _legacy_claims(text: str, document: Any) -> set[str]:
    """The provider entries and keys a deviation marker in *text* claims absent, dotted.

    The comment an earlier release read to keep a deleted entry out
    (``# DEVIATION: providers.openrouter: …``, or under the profile's own
    ``deviation_marker:``). A repo from before the saved copy has no other
    record of a deletion.
    """
    from .build_profile_load import RETIRED_PROVENANCE_KEY

    block = document.get("provenance") if document is not None else None
    own = block.get(RETIRED_PROVENANCE_KEY) if isinstance(block, dict) else None
    markers = {"DEVIATION", own} if isinstance(own, str) and own else {"DEVIATION"}
    claim = re.compile(
        rf"^\s*#\s*(?:{'|'.join(map(re.escape, sorted(markers)))}):\s*(providers\.[^\s:]+):",
        re.MULTILINE,
    )
    return set(claim.findall(text))


def _plan_providers(
    root: Path,
    item: Any,
    start: dict[str, Any],
    result: RevalidateResult,
    *,
    fill: bool = False,
    document: Any = None,
) -> Any:
    """The ``providers.yml`` this repo is brought to; refuses before anything is written.

    A packaged entry or key the file lacks is added, unless the saved copy
    *start* has it: then the operator deleted it on purpose. A packaged entry
    or key the catalog changed or removed since is never rewritten here: one
    the file still holds as the saved copy has it is listed for the operator.

    With *fill*, no saved copy covers the file, and an entry or key it lacks is
    as likely deleted as new: none is added. Each is listed for the operator,
    unless a deviation marker from an earlier release claims it absent
    (:func:`_legacy_claims`, read under *document*'s ``deviation_marker:``).
    """
    import click

    from .build_profile_updates import flatten, prefixes, preset_delta, render_path, subtree
    from .profile_cmd import _plan_provider_catalog

    deleted: set[str] = set()
    if item is not None:
        text = (root / PROVIDERS_FILENAME).read_text(encoding="utf-8")
        try:
            user = flatten(_plain(_safe_load(text, PROVIDERS_FILENAME) or {}))
        except BuildProfileError:
            # The file does not parse; the merge below refuses it in its own words.
            user = None
        if user is not None:
            present = prefixes(user)
            # With *fill*, *start* is empty and today's catalog stands in for it.
            deleted = {
                render_path(path)
                for path in prefixes(flatten(item.today if fill else start))
                if path[0] == "providers" and len(path) in (2, 3) and path not in present
            }
            claimed = _legacy_claims(text, document) if fill else set()
            for name in sorted(deleted if fill else ()):
                if name in claimed or name.rsplit(".", 1)[0] in deleted:
                    continue
                result.left_for_you.append(
                    f"{PROVIDERS_FILENAME}: {name}: the catalog OSPREY ships has it and this "
                    f"file does not; no saved copy says which of the two changed, so add it "
                    f"by hand if you want it"
                )
            for change in preset_delta(start, item.today):
                if change.kind != "added" and subtree(user, change.path) == change.old:
                    result.left_for_you.append(
                        f"{PROVIDERS_FILENAME}: {render_path(change.path)}: the catalog OSPREY "
                        f"ships has {_brief(change.new) if change.new else 'removed it'} "
                        f"(it had {_brief(change.old)}); change it by hand if you want that"
                    )
    try:
        return _plan_provider_catalog(root, keep_values=True, deleted=deleted)
    except click.UsageError as e:
        raise BuildProfileError(e.message) from e


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def revalidate_repo(root: Path, *, preset: str | None = None) -> RevalidateResult:
    """Apply what the presets changed to the deployment repo at *root*, in place.

    Every file is read, parsed and rewritten in memory first; the repo is
    touched only once the whole rewrite is planned, so a file that cannot be
    read leaves the repo exactly as it was.

    Args:
        root: The repo root; holds ``profile.yml`` in the current format.
        preset: The preset to fill from; default: the one the profile records.

    Returns:
        The diff of every changed file, and what was applied and left out.

    Raises:
        BuildProfileError: When the repo cannot be rewritten as it stands (a
            file that is not valid YAML, an unsafe spelling, a
            ``preset`` this OSPREY does not ship, a ``providers.yml`` that
            does not parse, a saved copy that cannot be read).
    """
    from .build_profile_updates import (
        PRESET_BASE_DIR,
        bundled_app_dir,
        copy_bundled_app,
        saved_copy_texts,
    )

    root = Path(root)
    before = _snapshot(root)
    result = RevalidateResult()
    writes: dict[str, str] = {}

    document = _load_text((root / PROFILE_FILENAME).read_text(encoding="utf-8"), PROFILE_FILENAME)
    if not isinstance(document, CommentedMap):
        raise BuildProfileError(f"{root / PROFILE_FILENAME} is not a mapping")

    # ── What the presets changed, providers.yml, provenance ─────────────────
    resolved = _resolve_preset(document, preset, root / PROFILE_FILENAME)
    result.preset = resolved
    plan, covered, app_digests = _apply_presets(root, document, resolved, writes, result)
    if (root / PROVIDERS_FILENAME).is_file():
        writes[PROVIDERS_FILENAME] = plan.text
        result.providers_kept = plan.carried
    preset_hash = None
    if resolved is not None:
        preset_hash = compute_preset_hash(resolved)
        stamp = preset_hash or "(unavailable)"
        # The packaged catalog's hash, not the repo file's: the saved copy
        # written below records the packaged catalog, and that is what a later
        # run compares the stamp with.
        _stamp_provenance(
            document, resolved, stamp, compute_providers_hash(packaged_catalog_path())
        )
        writes[PROFILE_FILENAME] = _restamp_header(_dump_text(document), resolved, stamp)
    else:
        writes[PROFILE_FILENAME] = _dump_text(document)

    # ── The saved copy: what the presets produce today ──────────────────────
    base_texts = saved_copy_texts(root, covered, digests=app_digests)
    held = root / PRESET_BASE_DIR
    old_base = (
        {p.relative_to(root).as_posix(): p for p in held.rglob("*") if p.is_file()}
        if held.is_dir()
        else {}
    )
    result.saved_copy = set(old_base) != set(base_texts) or any(
        path.read_text(encoding="utf-8") != base_texts[rel] for rel, path in old_base.items()
    )
    writes.update(base_texts)

    # ── Apply: nothing above touched the repo ───────────────────────────────
    for rel in sorted(set(old_base) - set(base_texts)):
        (root / rel).unlink(missing_ok=True)
    for rel, text in writes.items():
        path = root / rel
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    if resolved is not None:
        for name in result.copied_apps:
            copy_bundled_app(
                bundled_app_dir(resolved, name), root / APPS_DIRNAME / name, resolved, preset_hash
            )

    result.diff, result.changed = _diff(before, _snapshot(root))
    return result
