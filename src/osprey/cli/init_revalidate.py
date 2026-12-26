"""``osprey init --revalidate``: bring an existing deployment repo to this OSPREY, in place.

A repo made before logins spells its roster with the retired keys
(the ``RETIRED_*`` constants of :mod:`osprey.cli.build_profile_document`), keeps
its per-card files in the retired layer directory and runs the logbook and
knowledge cards as fake users pinned to a tier. This module rewrites such a repo
in place, with the round-trip writer so every comment the operator kept survives:

1. Each root entry still at a retired root path is moved to its current
   path, by the one plan :func:`osprey.repo_retired.plan_retired` makes. The
   moves are planned before every other step, which reads a moved entry
   through that plan, and made before every other step writes: ``git mv``
   where tracked, file by file into a successor that exists, every directory
   the moves empty removed. Once the rest is written, each profile value,
   pipeline line and ``.dockerignore`` pattern that names a retired path is
   rewritten on its line, keeping its spelling, each ``data:`` line is
   deleted, and stale canopy staging, the shipped data README and what is
   pruned from the dissolved ``data/`` are removed, ``data/`` itself once it
   ends empty. A pipeline line that holds only the bare name of a moved file
   is kept and listed to check by hand. What else lies in ``data/`` is never
   moved: it is listed to place by hand, with the host steps, the values to
   check by hand and the commands for a source in another repository. A file at both a retired
   root path and its successor stops the rewrite before anything is written.
2. The retired layer directory becomes ``tiers/`` (``git mv`` when the files are
   tracked).
3. The retired default-tier, tier-pin and role-target keys are renamed to
   ``default_tier``, ``users[].tier`` and ``authorization.roles.<r>.tier`` where
   they stand, in ``profile.yml`` and every variant overlay; the retired render
   catalog is dropped and the ``extra_mounts``, ``seed_base``
   and ``image`` it carried move to the top of the login file they name.
4. A file made from a retired preset and never edited (its data and its text
   below ``name:``, comments included, hash to what the previous release
   emitted) is re-emitted from the bundled login as ``tiers/<n>.yml``; the
   users that pinned the logbook or knowledge login leave the roster and that
   login joins ``shared:``. An edited file stays where it is, and the step left to
   do by hand is printed, as it is for every catalog field, role or pin the
   rewrite cannot carry over.
5. The retired write-posture keys (``control_system.writes_enabled`` and every
   ``control_system.connector.<type>.writes_enabled``) become the tier key
   ``control_system.writes`` by the rule the build applies at parse, in the
   profile, every overlay and every login file kept. A comment stanza the
   previous release shipped about them is replaced by the bundled preset's
   current one, a commented retired-key example is dropped, and any other
   prose about them, or a connector block the rewrite empties, is printed as a
   step left to do by hand.
   In the same files, ``approval.tools.<tool>`` for a switch-governed tool and
   the retired gallery write switch ``web.scaffold_gallery.write_enabled`` (any
   spelling, its bare block included) and every key of the removed Phoebus
   bridge (the ``phoebus`` section, its server entry, a server with
   ``extends: phoebus`` and an ``approval.tools`` policy for one of its tools)
   are deleted with their own comments; each file that lost one is reported.
   None leaves a step by hand.
6. What the presets changed since the repo last took them is applied
   (:mod:`osprey.cli.build_profile_updates`): the delta between the saved copy
   under ``.osprey/preset-base/`` and what the presets produce today, in
   ``profile.yml``, each tier file and ``triggers.yml``, where the file still
   holds the preset's old value. A file no saved copy covers starts from
   today's output while its recorded hash matches; otherwise every ``config:``
   leaf ``profile.yml`` lacks is filled once, as before, and whatever else the
   file lacks or states differently is listed. Each added ``config:`` leaf comes
   with the preset's comment; the retired ``app_template:`` key is dropped.
   A saved copy records what the presets produced then, so a key retired
   since is read, not refused.
   The deployment's own selections (the keys the manifest marks
   ``deployment-data`` or ``data-map``) are never written, and neither is
   ``control_system.writes``: the output names each. A change the operator
   overrode is theirs; one to a list compared as a whole, which the operator
   also changed, is listed once, as is a copied application whose bundled
   source changed. The saved copy is then rewritten to today's output.
7. ``providers.yml`` is completed, never rewritten: every value it states is
   kept, and only the entries and keys OSPREY ships that it lacks, and that
   the saved copy does not hold, are added. One the saved copy holds and the
   file lacks was deleted on purpose. A packaged value the catalog changed
   since, which the file still holds, is listed. With no saved copy and a
   changed catalog, nothing is added: what the file lacks is listed, unless a
   deviation marker from an earlier release claims it absent.
8. ``provenance:`` is restamped with the preset, its hash and the catalog's
   hash, and ``requires_osprey_version`` at the schema floor, so a release
   that predates the vocabulary refuses the rewritten repo.
9. The repo's own skills, agents, rules, output styles and hooks are named by
   path in ``profile.yml`` and each app: each now renders only where its path
   is named, and before every render carried all of them. A bare entry the
   repo ships a file for (``safety`` beside ``agent/rules/safety.md``) becomes the
   path in place; every other unnamed one is appended. Tiers inherit
   ``profile.yml``'s lists. A profile whose lists already name one by path is
   under that rule already, and the step is skipped.
10. Each facility tree ``profile.yml`` or a variant overlay builds from that
   still holds sources at retired paths (the facility half of the same plan,
   read where the root moves leave the tree, at ``<repo>/facility``) is
   moved to the current layout, after the root moves: ``git mv`` where
   tracked, file by file into a successor that exists, every retired
   directory the moves empty removed, and each authored ``deck:`` value under
   the retired decks directory rewritten on its line. Retired behaviour keys
   are renamed in place (``nominal`` to ``start``), and wiring stated one
   record per address is rewritten to one record per quantity, with a device
   added for each wired channel no layer placed. A scenario of the 2026.11.1
   form (``faults``, ``stopped_servers``, ``start``, ``channel_faults`` keyed
   by address, a ``still`` selection by model) is then rewritten where the
   tree decides every entry of it, and its ``start: true`` becomes an entry of
   the profile's start set. What is left is printed as steps to do by hand:
   each entry the tree does not decide, by file, its scenario left whole to
   rewrite by hand; each pair of scenarios that could be active together
   before and are refused together now, with the channels both change, to
   activate one of or to change; for a scenario that stopped a server, the
   server's status and health addresses, which still answer while it is
   active, to correct a description that says otherwise; and each comment the
   rewrite did not keep, at its line before the run, to put back. A tree in
   another repository (a mounted machine repository, a submodule) is not
   touched: the commands that move it, rename its keys and rewrite its wiring
   and its scenarios are printed as steps left to do by hand, the scenario
   rewrite last. A file at both a retired path and its successor, or wiring
   that cannot be rewritten, stops the rewrite.
11. Nothing is kept in a render's ``.claude/rules/``. Each rule file there
   that ``build/`` or a login render holds as the deployment's own (an edited
   facility description, a claimed copy) moves into ``agent/rules/<name>.md``;
   a copy of an OSPREY rule is written in piece form, its body under
   ``based_on``, the base fact of the bundled source. A profile file already
   at that slot is kept: one with the same text takes the move's place, and
   one that differs leaves the render's file where it is, listed to merge by
   hand. Every other ``agent/rules/`` copy of an OSPREY rule that states no
   ``based_on`` is given one. The ``rules/*`` and ``claude-md*`` ownership
   entries of each render's ``config.yml`` and manifest are dropped, so the
   next regen clears the directory.
12. A person's text in the retired flat layout, ``agent/context/<user>.md``
   for a person with a person file ``users/<user>.yml``, moves to
   ``agent/context/<user>/extra.md``. A file already at that slot with the
   same text takes the move's place; one that differs leaves both where they
   are, listed to merge by hand. Text the build refuses for any other reason
   (a name with no person file, a ``<user>/skills/`` directory) needs a
   decision and is left to the build's refusal, which names the fix.

Every file is read and rewritten in memory before the repo is touched, so a
file that cannot be read leaves the repo as it was. The result is reported as
a unified diff of every file changed.
"""

from __future__ import annotations

import difflib
import hashlib
import io
import json
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

import yaml
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import CommentMark, YAMLError
from ruamel.yaml.tokens import CommentToken

from osprey.profiles.providers import (
    PROVIDERS_FILENAME,
    compute_providers_hash,
    packaged_catalog_path,
)
from osprey.repo_layout import display_path, dissolved_names
from osprey.repo_retired import (
    RetiredRoot,
    after_moves_view,
    leftover_lines,
    plan_retired,
    source_of,
)
from osprey.simulation import DEFAULT_SCENARIOS_KEY
from osprey.utils.config_writer import _yaml as _ROUND_TRIP
from osprey.utils.workspace import (
    APPS_DIRNAME,
    LAYER_DIRNAMES,
    PROFILE_FILENAME,
    RETIRED_LAYER_DIRS,
    STATE_DIR_NAME,
    TIERS_DIRNAME,
    layer_dir_kind,
)
from osprey_connectors.errors import BuildProfileError
from osprey_facility.retired import (
    Clash,
    KeyRename,
    LineDelete,
    LineEdit,
    Move,
    RetiredLayout,
    move_script,
    render_script,
    repository_root,
)
from osprey_facility.roots import FacilityRoots
from osprey_facility.scenario_rewrite import ScenarioRewrite, old_form_keys, rewrite_scenarios
from osprey_facility.simulated_models import SIMULATION_MODELS_KEY
from osprey_facility.wiring_rewrite import Rewrite, old_form_files, replace_files, rewrite_wiring

from .build_profile_document import (
    _WEB_TERMINALS,
    _WT_LABEL,
    RENDER_KEYS,
    RETIRED_CATALOG_KEY,
    RETIRED_GALLERY_WRITE_KEY,
    RETIRED_WRITES_LEAF,
    WRITES_KEY_LEAF,
    _catalog_knobs,
    _kept_flat_leaf,
    _refuse_mixed_roster,
    _RosterSpellings,
    _scan_roster,
    _scan_writes,
    _tier_key_values,
    _WriteSpellings,
    governed_policy_spellings,
    governed_policy_tools,
    retired_approval_policy_message,
    retired_bridge_spellings,
    retired_gallery_write_spellings,
    retired_write_answer,
    write_spellings_conflict,
)
from .build_profile_emit import _drop_key_and_pre_comment
from .build_profile_load import _PROFILE_SCHEMA_MIN_OSPREY
from .build_profile_merge import compute_preset_hash
from .build_profile_presets import PRESET_DATA_BUNDLE_KEY
from .variant_selection import VARIANT_DIRNAME, known_variants, variant_profile_path

#: The directories whose files are read as tiers, retired ones first, so a file
#: in ``tiers/`` wins over a same-named one still in a retired directory.
_TIER_DIRS_RETIRED_FIRST: tuple[str, ...] = tuple(
    reversed([d for d in LAYER_DIRNAMES if layer_dir_kind(d) == "tier"])
)


#: :attr:`RetiredPreset.kind` of a card that is now a shared login.
_SHARED = "shared"


class RetiredPreset(NamedTuple):
    """One retired per-card preset, as the previous release emitted it."""

    kind: str
    """``tiers`` (a person's tier) or ``shared`` (a shared login): what the card is now."""
    successor: str
    """The bundled login, in ``tiers/``, that replaces it."""
    content_hash: str
    """:func:`_content_hash` of the preset's data."""
    text_hash: str
    """:func:`_text_hash` of the file the previous release emitted from it."""


#: The retired per-card presets by name. Both hashes are frozen here because
#: the retired presets leave the package. A file whose data AND text below its
#: ``name:`` line (comments included) still hash to them was never edited, so
#: re-emitting it from the successor loses nothing the operator wrote.
RETIRED_PRESETS: dict[str, RetiredPreset] = {
    "control-assistant-readonly": RetiredPreset(
        TIERS_DIRNAME,
        "readonly",
        "sha256:2cec7785b7fdb90d79c76d008a256ad1ecd34fe034eb417e5e6795a5e84c82f3",
        "sha256:a02b9e42d12e2de3bbdb609e7a638a8bf4f4d89b7609f3772de8adebba75c972",
    ),
    "control-assistant-readwrite": RetiredPreset(
        TIERS_DIRNAME,
        "readwrite",
        "sha256:2acb650dbf5027318c40cda9b4adf5acbe22caee21da6c98b2a781a32146b105",
        "sha256:5288b7f8f39680ca03c86302e8d9b131f63a6cfc6d589e5d921f7c763e4e012f",
    ),
    "control-assistant-admin": RetiredPreset(
        TIERS_DIRNAME,
        "admin",
        "sha256:fa466c4004df3ef3a2625f1d8d2c2aafbf793a754c1ea1cccf7e747998357b95",
        "sha256:a2ae0df9d1108dc3072d450abdaae9e91f8fea135606457928e271b19cc04647",
    ),
    "control-assistant-logbook": RetiredPreset(
        _SHARED,
        "logbook",
        "sha256:87a0465d2273266ff1cd5a1087ed49397e33fb3ecc4408e78ad813cedcbc5bf6",
        "sha256:f5afe72dceb1e5b17ef978dae78173b02a97699264e3974c4cf099de9cced910",
    ),
    "control-assistant-knowledge": RetiredPreset(
        _SHARED,
        "knowledge",
        "sha256:1fd8929fce26154def1b9aabb1115ddd7a9429c06abf80fb399587de03730e75",
        "sha256:c399b55a15895532bbbb591d115d1a6dd8df9f0e3efeb7d00b15a645053bd2e3",
    ),
}


class MovedLogin(NamedTuple):
    """A login file ``osprey init`` wrote into ``apps/`` before logins moved to ``tiers/``."""

    content_hash: str
    """:func:`_content_hash` of the file's data as ``osprey init`` emitted it."""
    text_hash: str
    """:func:`_text_hash` of that file's text."""


#: The bundled logins ``osprey init`` emitted into ``apps/<name>.yml``, by name,
#: hashed as it wrote them (shipped shadows named by path). Frozen here because
#: those files leave the package: one that still hashes to them was never
#: edited, so re-emitting it from ``tiers/<name>.yml`` loses nothing.
MOVED_APP_LOGINS: dict[str, MovedLogin] = {
    "logbook": MovedLogin(
        "sha256:3112606cd043738e4024400db26d283745fed0b87cdb1d4c8f60ba6f14a2d53a",
        "sha256:4770797d63a26b848f237c83205b797d86d9d59160d5bb0cef94fab300ac9b8b",
    ),
    "knowledge": MovedLogin(
        "sha256:093a14fb72f1270df22fdf1b80d4ede6a194907c51e1d9652e1d8405e4534d72",
        "sha256:90d4e76d0450d958eb1b8bdf8547c1b3d97b688f2b675558341b2e78bce1e102",
    ),
    "channel-finder": MovedLogin(
        "sha256:9a1397d6b6f266ebfd16857229e851c9aaa6e2ad3f4d33a0e338facada104c42",
        "sha256:94e9d2ea21ca44229c30f5ca8583c23d0ba6409d8cd34faa04bd271d6dee2557",
    ),
}

#: Keys a materialized layer carries that say where it came from, not what it is.
_IDENTITY_KEYS = ("name", "extends", "provenance")

#: The deployment preset whose roster comments a rewritten roster borrows.
_HOST_PRESET = "demo"

_MADE_FROM = re.compile(r"^#\s*Made from the bundled `([^`]+)` preset\.", re.MULTILINE)


@dataclass
class RevalidateResult:
    """What one rewrite changed, and what it left for the operator."""

    diff: str = ""
    manual_steps: list[str] = field(default_factory=list)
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
    """Files no saved copy covered, whose preset had moved on: filled the old way, once."""
    switched_from: str | None = None
    """The preset ``provenance:`` named, when ``--preset`` moved the profile to another."""
    saved_copy: bool = False
    """Whether the saved copy under ``.osprey/preset-base/`` was written or changed."""
    providers_kept: tuple[str, ...] = ()
    """The operator's own ``providers.yml`` entries carried over."""
    retired_policies: list[str] = field(default_factory=list)
    """One line per file that lost ``approval.tools.<tool>`` for a governed tool, naming them."""
    retired_keys: list[str] = field(default_factory=list)
    """One line per file that lost a retired key nothing reads, naming it."""


# ─────────────────────────────────────────────────────────────────────────────
# Comments under ruamel's round trip
#
# A comment that precedes a node is stored on the LAST node before it: the
# trailing slot of the previous key (or item), as one token holding that node's
# end-of-line comment, a newline, and every full comment line up to the next
# node. Removing or inserting a node therefore means re-cutting that token:
# lines indented deeper than the node's column still belong to the node before
# it; the rest precede what comes next.
# ─────────────────────────────────────────────────────────────────────────────


def _last_slot(container: Any, key: Any) -> tuple[dict, Any, int]:
    """The comment slot that trails ``container[key]``'s whole subtree.

    A flow collection (``access: [roster]``) is one line, so it is a leaf here:
    its own items' slots sit inside its brackets, and a comment block handed to
    one would be written there.
    """
    value = container[key]
    if _is_flow(value):
        return container.ca.items, key, 0 if isinstance(container, CommentedSeq) else 2
    if isinstance(value, CommentedMap) and len(value):
        return _last_slot(value, list(value.keys())[-1])
    if isinstance(value, CommentedSeq) and len(value):
        _end_to_last_item(value)
        return _last_slot(value, len(value) - 1)
    return container.ca.items, key, 0 if isinstance(container, CommentedSeq) else 2


def _end_to_last_item(seq: Any) -> None:
    """Move the comments after a block list into its last item's trailing slot.

    ruamel keeps the comment lines that follow a block list whose last item is a
    flow collection (``- {source: a}``) in the list's ``ca.end``, which it writes
    after whatever comes next in the parent; every other list keeps them in the
    last item's slot, where a key added after the list is placed after them.
    """
    end = getattr(seq.ca, "end", None)
    if not end:
        return
    text = "".join(
        " " * token.column + token.value if token.value.startswith("#") else token.value
        for token in end
    )
    slot = (seq.ca.items, len(seq) - 1, 0)
    own, column = _get_tail(slot)
    _set_tail(slot, (own or "\n") + text, column)
    seq.ca.end = []


def _is_flow(value: Any) -> bool:
    """Whether *value* is a collection written in flow style (``[a, b]``, ``{k: v}``)."""
    return isinstance(value, (CommentedMap, CommentedSeq)) and bool(value.fa.flow_style())


def _get_tail(slot: tuple[dict, Any, int]) -> tuple[str, int]:
    items, key, pos = slot
    entry = items.get(key)
    token = entry[pos] if entry and len(entry) > pos else None
    if isinstance(token, CommentToken):
        return token.value, token.column
    return "", 0


def _set_tail(slot: tuple[dict, Any, int], text: str, column: int = 0) -> None:
    items, key, pos = slot
    entry = items.setdefault(key, [None, None, None, None])
    while len(entry) <= pos:
        entry.append(None)
    entry[pos] = None if text in ("", "\n") else CommentToken(text, CommentMark(column))


def _split_eol(text: str) -> tuple[str, str]:
    """``(end-of-line comment, the full lines after it)`` of one trailing token."""
    if "\n" not in text:
        return text, ""
    eol, rest = text.split("\n", 1)
    return eol, rest


def _split_inner(rest: str, column: int) -> tuple[str, str]:
    """Cut *rest* into the leading comment lines indented past *column*, and the remainder."""
    lines = rest.splitlines(keepends=True)
    cut = 0
    for line in lines:
        stripped = line.lstrip(" ")
        if not stripped.startswith("#") or len(line) - len(stripped) <= column:
            break
        cut += 1
    return "".join(lines[:cut]), "".join(lines[cut:])


def _join_tail(eol: str, rest: str) -> str:
    return eol + "\n" + rest if (eol or rest) else ""


def _drop_node(container: Any, key: Any, pred: tuple[dict, Any, int] | None, column: int) -> None:
    """Delete ``container[key]`` with its own comments, keeping the next node's.

    *pred* is the slot trailing the node before it; ``None`` when the node is
    the first of its block, whose leading comment then stays where it is.
    """
    _x_eol, x_rest = _split_eol(_get_tail(_last_slot(container, key))[0])
    _inner_x, outer_x = _split_inner(x_rest, column)
    if pred is not None:
        p_text, p_col = _get_tail(pred)
        p_eol, p_rest = _split_eol(p_text)
        inner_p, _ = _split_inner(p_rest, column)
        _set_tail(pred, _join_tail(p_eol, inner_p + outer_x), p_col)
    container.ca.items.pop(key, None)
    del container[key]


def _place_after(
    pred: tuple[dict, Any, int], container: Any, key: Any, column: int, comment: list[str]
) -> None:
    """Hand what followed *pred* to ``container[key]``, just inserted after it, under *comment*.

    *pred* is read before the insertion; the new node's trailing slot after it.
    """
    p_text, p_col = _get_tail(pred)
    p_eol, p_rest = _split_eol(p_text)
    inner, outer = _split_inner(p_rest, column)
    lead = "".join(" " * column + line + "\n" for line in comment)
    _set_tail(pred, _join_tail(p_eol, inner + lead), p_col)
    slot = _last_slot(container, key)
    k_text, k_col = _get_tail(slot)
    k_eol, _ = _split_eol(k_text)
    _set_tail(slot, _join_tail(k_eol, outer), k_col)


# ─────────────────────────────────────────────────────────────────────────────
# What the bundled deployment preset says about the new roster keys
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _PresetRoster:
    """Comments the bundled deployment preset writes around ``shared:``."""

    shared_lead: list[str] = field(default_factory=list)
    shared_items: dict[str, tuple[str, int]] = field(default_factory=dict)
    shared_group_lead: list[str] = field(default_factory=list)
    shared_group: dict[str, str] = field(default_factory=dict)


def _comment_block_above(lines: list[str], index: int) -> list[str]:
    """The contiguous comment lines right above ``lines[index]`` at its indentation."""
    indent = len(lines[index]) - len(lines[index].lstrip(" "))
    block: list[str] = []
    for line in reversed(lines[:index]):
        stripped = line.lstrip(" ")
        if not stripped.startswith("#") or len(line) - len(stripped) != indent:
            break
        block.append(stripped)
    return list(reversed(block))


#: The landing section shared cards show in, and its retired spelling.
_SHARED_GROUP_TYPE = "shared"
_RETIRED_SHARED_GROUP_TYPE = "apps"
_SHARED_GROUP_LINES = (
    f"- type: {_SHARED_GROUP_TYPE}",
    f"- type: {_RETIRED_SHARED_GROUP_TYPE}",
)


def _preset_roster() -> _PresetRoster:
    """Read the shared-card comments out of the bundled deployment preset.

    They are the preset's own words, so a rewritten roster reads exactly like
    the one ``osprey init`` writes today.
    """
    from .build_profile_presets import _load_preset_raw

    found = _PresetRoster()
    try:
        _raw, path = _load_preset_raw(_HOST_PRESET)
    except BuildProfileError:
        return found
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "shared:" and not found.shared_lead:
            found.shared_lead = _comment_block_above(lines, i)
            for item in lines[i + 1 :]:
                match = re.match(r"^(\s*- ([^\s#]+)\s*)(#.*)?$", item)
                if not match:
                    break
                if match.group(3):
                    found.shared_items[match.group(2)] = (match.group(3), len(match.group(1)))
        elif stripped in _SHARED_GROUP_LINES and not found.shared_group_lead:
            found.shared_group_lead = _comment_block_above(lines, i)
            found.shared_group = {"type": _SHARED_GROUP_TYPE}
            indent = len(line) - len(line.lstrip(" ")) + 2
            for item in lines[i + 1 :]:
                match = re.match(rf"^ {{{indent}}}(\w+): (.+)$", item)
                if not match:
                    break
                found.shared_group[match.group(1)] = match.group(2)
    return found


# ─────────────────────────────────────────────────────────────────────────────
# The roster rewrite
# ─────────────────────────────────────────────────────────────────────────────


def _content_hash(data: Any) -> str:
    """Hash of a layer's own keys, without the ones that only say where it came from."""
    if isinstance(data, dict):
        data = {k: v for k, v in data.items() if k not in _IDENTITY_KEYS}
    canonical = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _layer_source(text: str, data: Any) -> str | None:
    """The preset a materialized layer file names as its source, if any."""
    if isinstance(data, dict):
        provenance = data.get("provenance")
        preset = provenance.get("preset") if isinstance(provenance, dict) else None
        if isinstance(preset, str):
            return preset
    match = _MADE_FROM.search(text)
    return match.group(1) if match else None


def _locate(
    mapping: Any, target: tuple[str, ...], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[Any, str]]:
    """Every ``(container, key)`` under *mapping* whose dotted path from it is *target*."""
    if not isinstance(mapping, dict):
        return
    for key in list(mapping.keys()):
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if path == target:
            yield mapping, key
        elif target[: len(path)] == path:
            yield from _locate(mapping[key], target, path)


def _rename_key(container: Any, key: str, new_leaf: str, *, whole: bool = False) -> None:
    """Rename *key* to end in *new_leaf*, keeping its position and its comments.

    With *whole*, *new_leaf* is the whole new key, dots and all.
    """
    if whole:
        renamed = new_leaf
    else:
        renamed = key.rsplit(".", 1)[0] + "." + new_leaf if "." in key else new_leaf
    position = list(container.keys()).index(key)
    comment = container.ca.items.pop(key, None)
    value = container.pop(key)
    container.insert(position, renamed, value)
    if comment is not None:
        # An end-of-line comment is stored at an absolute column; keep the gap
        # the author left after the value rather than the column it sat at.
        token = comment[2] if len(comment) > 2 else None
        if isinstance(token, CommentToken) and not token.value.startswith("\n"):
            comment[2] = CommentToken(
                token.value, CommentMark(max(0, token.column + len(renamed) - len(key)))
            )
        container.ca.items[renamed] = comment


def _predecessor(container: Any, key: Any) -> tuple[dict, Any, int] | None:
    keys = (
        list(range(len(container)))
        if isinstance(container, CommentedSeq)
        else list(container.keys())
    )
    position = keys.index(key)
    return _last_slot(container, keys[position - 1]) if position else None


def _key_column(container: Any, key: Any, default: int) -> int:
    try:
        return int(container.lc.key(key)[1])
    except (AttributeError, KeyError, TypeError, IndexError):
        return default


def _item_column(seq: Any, default: int) -> int:
    """The column of the ``-`` of *seq*'s items."""
    try:
        line_col = seq.lc.item(0)
    except (AttributeError, KeyError, TypeError, IndexError):
        return default
    # An item added in memory has no position yet.
    return default if line_col is None else int(line_col[1]) - 2


def _rewrite_roster_keys(document: Any, source: str) -> dict[str, dict[str, Any]]:
    """Rename the retired roster keys in place; drop the catalog.

    A retired key spelled beside its successor with the same value is dropped
    rather than renamed.

    Returns:
        Every field the dropped catalog carried, as ``{name: {knob: value}}``.

    Raises:
        BuildProfileError: When one key is spelled both ways with two values.
    """
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        return {}
    found = _RosterSpellings()
    _scan_roster(config, (), found)
    _refuse_mixed_roster(found, source)

    def drop(container: Any, key: str) -> None:
        _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))

    for container, key in found.default_old:
        if found.default_new:
            drop(container, key)
        else:
            _rename_key(container, key, "default_tier")
    for container, key in found.users_old:
        if "tier" in container:
            drop(container, key)
        else:
            _rename_key(container, key, "tier")
    for container, key, role in found.roles_old:
        if role in found.roles_new:
            drop(container, key)
        else:
            _rename_key(container, key, "tier")

    catalog: dict[str, dict[str, Any]] = {}
    for container, key, path, value in found.catalog:
        for name, knob, knob_value in _catalog_knobs(path, value):
            catalog.setdefault(name, {})[knob] = knob_value
        column = _key_column(container, key, 0)
        _drop_node(container, key, _predecessor(container, key), column)
    return catalog


# ─────────────────────────────────────────────────────────────────────────────
# The write-posture rewrite
#
# The retired ``control_system.writes_enabled`` and every
# ``control_system.connector.<type>.writes_enabled`` become the one tier key,
# ``control_system.writes``, by one rule
# (:func:`~osprey.cli.build_profile_document.retired_write_answer`; ``never``
# in an app). The keys are rewritten in the round-trip tree; the comments that
# described them are rewritten as text afterwards, because a comment is not a
# node: a stanza the previous release shipped is replaced by the current
# preset's, a commented retired-key example is dropped, and any other prose
# about the retired keys is left for the operator.
# ─────────────────────────────────────────────────────────────────────────────


class WriteStanza(NamedTuple):
    """One comment stanza the previous release shipped about the retired write keys.

    The stanza is the ``old_lines`` lines right above the ``anchor`` line, in
    the file AFTER the keys are rewritten; it is replaced by the
    ``new_lines`` lines right above that line in the bundled ``preset`` today,
    or above ``preset_anchor`` where the preset's line has since moved on from
    the one an operator's file still holds. Lines are compared without their
    indentation, and the replacement takes the anchor's indentation in the file
    it lands in. ``new_lines`` of 0 drops the stanza, whatever the preset holds:
    its subject left the preset, so its anchor may have too.
    """

    preset: str
    """The bundled preset (``tiers/<n>`` or a deployment preset) holding the successor."""
    anchor: str
    """The line below the stanza, stripped; the same in both releases."""
    old_lines: int
    old_hash: str
    """:func:`_stanza_hash` of the previous release's stanza."""
    new_lines: int
    new_hash: str
    """:func:`_stanza_hash` of the preset's stanza today, which locates it there."""
    preset_anchor: str | None = None
    """The line below the stanza in the bundled preset, stripped, when it is not ``anchor``."""


#: The stanzas the previous release shipped, by frozen hash: the old text
#: leaves the package with this release, so only its hash is kept. A stanza
#: that still hashes to one of these was never edited, so replacing it with
#: the preset's current words loses nothing the operator wrote.
WRITE_STANZAS: tuple[WriteStanza, ...] = (
    WriteStanza(
        "demo",
        "control_system.writes: allowed",
        7,
        "sha256:ac361105ab01d4cd2a662d5f42d71ee2fa27841d59519084cb1313f05c12e940",
        6,
        "sha256:cc7a570eed0b6ebf581c8f97ed5ff6ac4526148138141ce38a46aa8082fee24e",
        "control_system.writes: asked",
    ),
    WriteStanza(
        "demo",
        "# Where the simulator runs: `served` is its container over Channel Access; `in_process` is inside this process, with no container.",
        4,
        "sha256:af5020608bfe8231dea1508462dd9880cbb16c3e7cc680e01c565692e127d15a",
        0,
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    WriteStanza(
        "demo",
        "# Channel the target switch reads to prove the live machine is reachable.",
        3,
        "sha256:ce6a8cf56ab8a75fd66cda2b9d67d9a9e465bae5e3d03f25c8aba1ca6e265e75",
        0,
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    WriteStanza(
        "demo",
        "# Seconds an ENS lookup, a property read or a property set is given.",
        1,
        "sha256:eacda895bd3b9b217dea11b3de9c5bdaf04bdba82a45e527c43ced885e4329e2",
        1,
        "sha256:c71d12de9f95e34dfe6e9a4e3c62c6b4a26e59b90b1c73eee9373493289b4c6b",
    ),
    WriteStanza(
        "demo",
        "# Property the target switch reads to prove this machine is reachable.",
        3,
        "sha256:268822f74f972ad272b373bc687b5419e76c3c45be3fd9d141daa8562253af2f",
        0,
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    WriteStanza(
        "demo",
        "# control_system.connector.tango.probe_channel: sys/tg_test/1/ampli",
        2,
        "sha256:09c939480a710bcd937052fb6ca9076e2b1f1ba29bbb7f5a92e64cd4fe68ae90",  # osprey:not-a-port — digest digits
        1,
        "sha256:a8668b9914da648f2c88cf1cef503f5d2ef4ff64bd642957c7f2d0b594d6df1e",
    ),
    # The writes-check hook's entry, which named the retired key; a stanza is
    # compared line by line, so a list entry's own comment is one too.
    WriteStanza(
        "demo",
        "- limits            # Enforce per-channel min/max limits before writes",
        1,
        "sha256:e80aca8e8c01cb79c19c83637e2958d48b8e86843a5b865a4ea618be86d3806e",
        1,
        "sha256:8f18a376a22a4d0943887f7020bc7a6c0536d21039ee1f22ab541b117a133999",
    ),
    # The stand-in's comment, which named the banner the real machine wears.
    WriteStanza(
        "demo",
        "# Delete the line on a laptop: the simulator image is amd64-only, so a",
        3,
        "sha256:7557ddf3c86a9245e4d5b1dc31a72d46a89e8c2fd425b42702f6c42170e11afe",
        3,
        "sha256:24247dd971887136c2a7e38327cc656e7a5c6d9ee9b6bcaa6bb5fed6e8c0b477",
    ),
    # The display-name example, which named the facility's machine "Real machine".
    # Both deployment presets ship these lines, so one row covers both.
    WriteStanza(
        "demo",
        "# control_system.target_display_names.standin: Rehearsal",
        2,
        "sha256:7fbcc759924ac0e790c9b07421fd57505d4df780eca762851a2fafd3d947d2fe",
        2,
        "sha256:586b24046e04e19a42a37e47a41500534b1288867d6318a10ae937cf33363cbf",
    ),
    # The venue comment, which spelled the container venue `served`.
    WriteStanza(
        "demo",
        "# control_system.connector.virtual_accelerator.response_delay_ms: 10",
        3,
        "sha256:63e625b48122aeda1e3fa534eee492062bdf6d6d36d2c156b6ec72d0aa71a89d",
        3,
        "sha256:156f70bab5a95e0228ffcb70d2b9239eaafcc4e738f62ecfd08891ca15e72486",
    ),
    # The virtual accelerator's default label is Virtual (was Simulator).
    WriteStanza(
        "demo",
        "# Limits are optional. `enabled: false` = no limits at all. `mode:",
        1,
        "sha256:2c7bb7dd44c3bb487f02d2d985d228835cc477d98fb294422c7574e1d11908cc",
        1,
        "sha256:ca2345aa373c1281fc3b29ae493a379a81d835cfc532444363bff1de92a39ab1",
    ),
    WriteStanza(
        "hello-world",
        "# The SECOND guard: every write is checked against the records in",
        1,
        "sha256:2c7bb7dd44c3bb487f02d2d985d228835cc477d98fb294422c7574e1d11908cc",
        1,
        "sha256:ca2345aa373c1281fc3b29ae493a379a81d835cfc532444363bff1de92a39ab1",
    ),
    # The approval block's words, which now say the slider decides for the
    # tools the write switch governs.
    WriteStanza(
        "demo",
        "approval.enabled: true",
        3,
        "sha256:f559167d66c10f91eb024fd3f8cd27ff24e77ae987ec7e6c96464710acadfdaf",
        4,
        "sha256:cdcc4f753da2040b7472a81ef99f4c8ce6c0db5f8a99f1d329927456cb2b828c",
    ),
    WriteStanza(
        "demo",
        "approval.tools.channel_read: skip",
        3,
        "sha256:fcde28785b5bed12ec45b719243409fcb553a64337e45424854b6380f7bd1c43",
        6,
        "sha256:b5b4f69cc82513f1dbe833a6bb79f28a3ceaae681c69ac712c1aacc6c0392abc",
    ),
    WriteStanza(
        "hello-world",
        "# write is refused before the limits check or the approval prompt is even",
        1,
        "sha256:cae435052c5791048c3acd5a74b7d278beac811cf47826bd2bd16e17c49823e9",
        1,
        "sha256:383412beeae8fa33449e63d1ebdb2e794e1a6ee70ec4c6d3d20334dd15d88562",
    ),
    WriteStanza(
        "hello-world",
        "control_system.writes: never",
        1,
        "sha256:88194b282cd242f33511a448710834fec5058da5c5925ba1d331d998f33bcfcb",
        1,
        "sha256:0d878f39d94a995eb416fd0ff186946e2619cb5347f9deef398c7a3a1febfe5b",
    ),
    WriteStanza(
        "tiers/readonly",
        "# at every write surface: channel-write tools land in the rendered",
        4,
        "sha256:2651efc04017af2746b818e064ecf4b10f6748a79877c69bea8d5421162c60ba",
        3,
        "sha256:afe4814f5c9f725d1aa17a0ab628d0ed68f29c3e53a4cc1b79f7695ef16b3312",
    ),
    WriteStanza(
        "tiers/readonly",
        "control_system.writes: never",
        6,
        "sha256:6e8ec4d3d2c95777f8c7e9233505b1d3b700599c74998cbe972141ed9e484ed7",
        3,
        "sha256:4560e9dbfe539a16a4d4776cb1eaa868e0fe95154859b489c59799534ab51466",
    ),
    WriteStanza(
        "tiers/readonly",
        "web.ui_mode: simple",
        7,
        "sha256:5607897a863657e458e63b0c944ef857ccf59ec05baadf2828a6722ea2f9bade",
        0,
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    WriteStanza(
        "tiers/readwrite",
        "#",
        6,
        "sha256:b27562646623c3588a64e7185477ae24ef4b3cad9757733725209f53f60bcf86",
        4,
        "sha256:389c501b048b278a8c50d9a86457a73edbb07952510527fe9d504465e8c1bd31",
    ),
    WriteStanza(
        "tiers/readwrite",
        "control_system.writes: allowed",
        6,
        "sha256:f570e2a1d6767f477cb13bf517f0012496dc1fc8604a710519ac91bddca0f2dc",
        2,
        "sha256:5bad65a1da7fdf15488a9490dbd180e08ca051f1b0f4b0ebff6e6bed261d4434",
        "control_system.writes: asked",
    ),
    WriteStanza(
        "tiers/readwrite",
        "web.ui_mode: expert",
        3,
        "sha256:186325d335e1f00d44104d4cd0da7d7e928117eea5c8257369259cabbf0b8096",
        0,
        "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    WriteStanza(
        "tiers/admin",
        "# What makes this the admin tier is the deployment-editing block below, not a",
        5,
        "sha256:10020b2115f76dd4b0400534961374c024fcc9795a1c579f4dea2635433abf30",
        2,
        "sha256:e83a36e54cb84e7195fe19a4ee5bfe3e5b1ed0a87d7c0d3855a0314569cc6cf1",
    ),
    WriteStanza(
        "tiers/logbook",
        "#",
        3,
        "sha256:7c4114f59e4681876a8e717a2b4473341cb08217693ec7e6b6a874383d5cea71",
        2,
        "sha256:45f8414a6ae749ae66d67bab745ac0e474b11e48197a6c6ee4f523604e6eb3bc",
    ),
    WriteStanza(
        "tiers/logbook",
        "control_system.writes: never",
        2,
        "sha256:95d2f2142ddaed64959e9ae2e542ce94bc197b53e6b7e8471578f356d70582fd",
        1,
        "sha256:b9c78100d99e0727d05425c92d85d96b59af2bc35f680a150f8be51d51815def",
    ),
    WriteStanza(
        "tiers/knowledge",
        "#",
        3,
        "sha256:7c4114f59e4681876a8e717a2b4473341cb08217693ec7e6b6a874383d5cea71",
        2,
        "sha256:45f8414a6ae749ae66d67bab745ac0e474b11e48197a6c6ee4f523604e6eb3bc",
    ),
    WriteStanza(
        "tiers/knowledge",
        "control_system.writes: never",
        2,
        "sha256:95d2f2142ddaed64959e9ae2e542ce94bc197b53e6b7e8471578f356d70582fd",
        1,
        "sha256:b9c78100d99e0727d05425c92d85d96b59af2bc35f680a150f8be51d51815def",
    ),
    WriteStanza(
        "tiers/channel-finder",
        "#",
        3,
        "sha256:7c4114f59e4681876a8e717a2b4473341cb08217693ec7e6b6a874383d5cea71",
        2,
        "sha256:45f8414a6ae749ae66d67bab745ac0e474b11e48197a6c6ee4f523604e6eb3bc",
    ),
    WriteStanza(
        "tiers/channel-finder",
        "control_system.writes: never",
        2,
        "sha256:95d2f2142ddaed64959e9ae2e542ce94bc197b53e6b7e8471578f356d70582fd",
        1,
        "sha256:b9c78100d99e0727d05425c92d85d96b59af2bc35f680a150f8be51d51815def",
    ),
)

#: A commented example of a retired write key, any spelling: dropped.
_RETIRED_WRITE_EXAMPLE = re.compile(r"^\s*#\s*(?:[^\s#:]+\.)?writes_enabled\s*:")

#: The tier key, dotted from ``config:``.
_TIER_KEY = f"control_system.{WRITES_KEY_LEAF}"

#: The tier key in its dotted spelling, as a line of a ``config:`` block.
_TIER_KEY_LINE = re.compile(r"^\s*control_system\.writes\s*:")


def _stanza_hash(lines: list[str]) -> str:
    """Hash of a stanza's lines with their indentation and line ends removed."""
    canonical = "\n".join(line.strip() for line in lines)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _preset_stanza(stanza: WriteStanza) -> list[str] | None:
    """The lines the bundled preset writes above *stanza*'s anchor today; ``None`` if it no longer does."""
    from .build_profile_presets import _presets_dir

    if not stanza.new_lines:
        return []
    path = _presets_dir() / f"{stanza.preset}.yml"
    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except OSError:
        return None
    anchor = stanza.preset_anchor or stanza.anchor
    for index, line in enumerate(lines):
        if line.strip() != anchor or index < stanza.new_lines:
            continue
        region = lines[index - stanza.new_lines : index]
        if _stanza_hash(region) == stanza.new_hash:
            column = _indent(line)
            return [entry[min(column, _indent(entry)) :] for entry in region]
    return None


def _rewrite_write_keys(document: Any, rel: str, steps: list[str], *, shared: bool = False) -> bool:
    """Rewrite the retired write-posture keys of one document to the tier key, in place.

    The decision is :func:`retired_write_answer`'s, except
    for a shared login (*shared*) and a login file still in ``apps/``, which
    is moved to ``tiers/`` as one: both are always ``never``, so a shared
    login's file never says ``allowed``. The rewrite keeps comments: the tier
    key takes the place of the retired flat
    key the render reads, else goes at the end of a nested ``control_system:``
    block, else in front of the first per-type key. A connector block the
    rewrite empties is reported in *steps*, not removed.

    A document that also spells ``control_system.writes`` with the tier the
    retired keys amount to keeps it, and the retired keys are dropped.

    Returns:
        Whether the document spelled a retired key.

    Raises:
        BuildProfileError: When it also spells ``control_system.writes`` with
            another tier, naming the line to delete by hand.
    """
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        return False
    found = _WriteSpellings()
    _scan_writes(config, (), None, found)
    if not (found.flat or found.per_type):
        return False
    if found.new:
        conflict = write_spellings_conflict(config, found, rel)
        if conflict is not None:
            raise conflict
        leaves = [(c, k) for c, k, _top in found.flat] + [(c, k) for c, k, _t, _n in found.per_type]
        for container, key in leaves:
            _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))
        return True
    answer = (
        "never"
        if shared or PurePosixPath(rel).parts[0] == APPS_DIRNAME
        else retired_write_answer(config) or "never"
    )

    kept = _kept_flat_leaf(found)

    if kept is None and found.block is not None:
        block: Any = found.block  # a CommentedMap: the document is round-trip loaded
        last = list(block.keys())[-1]
        pred = _last_slot(block, last)
        column = _key_column(block, next(iter(block)), 2)
        block.insert(len(block), WRITES_KEY_LEAF, answer)
        _place_after(pred, block, WRITES_KEY_LEAF, column, [])
    elif kept is None:
        top = found.per_type[0][2]
        commented: Any = config
        commented.insert(list(config.keys()).index(top), _TIER_KEY, answer)

    for container, key, _top, name in found.per_type:
        _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))
        if container is not config and not len(container):
            steps.append(
                f"{rel}: `control_system.connector.{name}` held only the retired "
                f"`{RETIRED_WRITES_LEAF}`, so it is now empty; delete it, or give "
                f"that machine the settings it needs"
            )
    for container, key, _top in found.flat:
        if kept is not None and container is kept[0] and key == kept[1]:
            continue
        _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))
    if kept is not None:
        container, key = kept
        _rename_key(container, key, WRITES_KEY_LEAF)
        renamed = key.rsplit(".", 1)[0] + "." + WRITES_KEY_LEAF if "." in key else WRITES_KEY_LEAF
        old = container[renamed]
        old_text = str(old).lower() if isinstance(old, bool) else str(old)
        container[renamed] = answer
        # The end-of-line comment keeps the gap the author left after the value.
        commented_map: Any = container  # a CommentedMap: the document is round-trip loaded
        entry = commented_map.ca.items.get(renamed)
        token = entry[2] if entry and len(entry) > 2 else None
        if isinstance(token, CommentToken) and not token.value.startswith("\n"):
            column = max(0, token.column + len(answer) - len(old_text))
            entry[2] = CommentToken(token.value, CommentMark(column))
    return True


def _move_tier_type(document: Any, rel: str, steps: list[str]) -> bool:
    """Move a tier's ``control_system.type`` to its start, in place.

    The type is the deployment's; a tier that set one to start its logins on
    another machine now names that machine as the start, which the login asks
    for at its first open through the gated switch. Only the flat spelling a
    tier file carries under ``config:`` is moved, keeping its line and comment.
    A type that names no single target, a nested spelling and a file that
    already names its start are left and printed in *steps*; the build refuses
    the type until they are resolved.

    Returns:
        Whether the document was changed.
    """
    from .build_profile_start import TYPE_KEY, TYPE_TO_START

    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        return False
    start_key = "control_system.target_switch.start"
    if TYPE_KEY not in config:
        nested = config.get("control_system")
        if isinstance(nested, dict) and "type" in nested:
            steps.append(
                f"{rel} sets `control_system.type`, which is the deployment's; remove it, "
                f"or set `{start_key}` to `live`, `va` or `standin`"
            )
        return False
    connector = config[TYPE_KEY]
    if start_key in config:
        steps.append(
            f"{rel} sets both `{TYPE_KEY}: {connector}` and "
            f"`{start_key}: {config[start_key]}`; delete the type line"
        )
        return False
    target = TYPE_TO_START.get(str(connector))
    if target is None:
        steps.append(
            f"{rel} sets `{TYPE_KEY}: {connector}`, which is the deployment's and names no "
            f"start target; remove it, or set `{start_key}` to `live`, `va` or `standin`"
        )
        return False
    _rename_key(config, TYPE_KEY, "target_switch.start")
    config[start_key] = target
    steps.append(
        f"{rel} set `{TYPE_KEY}: {connector}`, which is the deployment's; it now reads "
        f"`{start_key}: {target}`, which its logins ask for at their first open "
        f"through the target switch"
    )
    return True


def _drop_governed_policies(document: Any, rel: str, report: list[str]) -> bool:
    """Remove ``approval.tools.<tool>`` for every governed tool of one document, in place.

    The same set and spellings the parse point refuses
    (:func:`~osprey.cli.build_profile_document.governed_policy_tools`), removed
    with the comment-keeping helpers; an ``approval.tools`` or ``approval``
    mapping the removal empties goes too. Each document that lost a line is
    reported in *report* (:attr:`RevalidateResult.retired_policies`) with the
    consequences of the drop: nothing is left to do by hand.

    Returns:
        Whether anything was removed.
    """
    config = document.get("config") if isinstance(document, dict) else None
    if not isinstance(config, dict):
        return False
    hits = governed_policy_spellings(config, governed_policy_tools(document))
    if not hits:
        return False
    for container, key, _tool, parents in hits:
        if key not in container:
            continue
        _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))
        node = container
        for parent, parent_key in reversed(parents):
            if len(node) or parent.get(parent_key) is not node:
                break
            _drop_node(
                parent,
                parent_key,
                _predecessor(parent, parent_key),
                _key_column(parent, parent_key, 0),
            )
            node = parent
    tools = sorted({tool for _c, _k, tool, _p in hits})
    report.append(f"{rel}: {retired_approval_policy_message(tools)}")
    return True


def _drop_gallery_write_key(document: Any, rel: str, report: list[str]) -> bool:
    """Remove ``web.scaffold_gallery.write_enabled`` from one document, in place.

    Every spelling the parse point refuses
    (:func:`~osprey.cli.build_profile_document.retired_gallery_write_spellings`),
    the bare block included, goes with its own comment; a mapping the removal
    empties goes too. The gallery writes nothing, so the key switched nothing
    and nothing is left to do by hand. Each document that lost it is reported
    in *report* (:attr:`RevalidateResult.retired_keys`).

    Returns:
        Whether anything was removed.
    """
    config = document.get("config") if isinstance(document, dict) else None
    chains = retired_gallery_write_spellings(config)
    if not chains:
        return False
    for chain in chains:
        container, key = chain[-1]
        if key not in container:
            continue
        _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))
        node = container
        for parent, parent_key in reversed(chain[:-1]):
            if len(node) or parent.get(parent_key) is not node:
                break
            _drop_node(
                parent,
                parent_key,
                _predecessor(parent, parent_key),
                _key_column(parent, parent_key, 0),
            )
            node = parent
    report.append(
        f"{rel}: `{RETIRED_GALLERY_WRITE_KEY}` deleted: the scaffold gallery no longer writes"
    )
    return True


def _drop_bridge_keys(document: Any, rel: str, report: list[str]) -> bool:
    """Remove every key of the removed Phoebus bridge from one document, in place.

    The spellings the parse point refuses
    (:func:`~osprey.cli.build_profile_document.retired_bridge_spellings`), each
    with its own comment; a mapping the removal empties goes too. Nothing reads
    them, so nothing is left to do by hand. Each document that lost one is
    reported in *report* (:attr:`RevalidateResult.retired_keys`).

    Returns:
        Whether anything was removed.
    """
    config = document.get("config") if isinstance(document, dict) else None
    hits = retired_bridge_spellings(config)
    if not hits:
        return False
    for _dotted, chain in hits:
        container, key = chain[-1]
        if key not in container:
            continue
        _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))
        node = container
        for parent, parent_key in reversed(chain[:-1]):
            if len(node) or parent.get(parent_key) is not node:
                break
            _drop_node(
                parent,
                parent_key,
                _predecessor(parent, parent_key),
                _key_column(parent, parent_key, 0),
            )
            node = parent
    spelled = ", ".join(f"`{dotted}`" for dotted, _chain in hits)
    report.append(f"{rel}: {spelled} deleted: the Phoebus bridge was removed")
    return True


def _rewrite_write_prose(text: str, rel: str, steps: list[str], *, rewrote: bool) -> str:
    """*text* with the previous release's write-posture comments brought to this one.

    A stanza in :data:`WRITE_STANZAS` is replaced by the bundled preset's
    current stanza, and every commented example of a retired write key is
    dropped. Prose left describing the retired keys — a comment line that names
    ``writes_enabled``, the comment above a dropped example, or (when
    *rewrote*) the comment above the tier key the rewrite wrote — is named in
    *steps* for a hand edit. A line that is not a whole comment (the end of a
    ``hooks:`` entry, say) is never named; only a stanza replaces one.
    """
    lines = text.splitlines(keepends=True)
    replacements: list[tuple[int, int, list[str]]] = []
    for stanza in WRITE_STANZAS:
        for index, line in enumerate(lines):
            if line.strip() != stanza.anchor or index < stanza.old_lines:
                continue
            start = index - stanza.old_lines
            if _stanza_hash(lines[start:index]) != stanza.old_hash:
                continue
            if any(s < index and start < e for s, e, _ in replacements):
                continue
            current = _preset_stanza(stanza)
            if current is None:
                continue
            pad = " " * _indent(line)
            replacements.append(
                (start, index, [pad + entry if entry.strip() else entry for entry in current])
            )
    # Each line paired with whether a replaced stanza now sits right above it.
    marked = [(line, False) for line in lines]
    for start, end, new in sorted(replacements, reverse=True):
        marked[start : end + 1] = [(line, True) for line in new] + [(marked[end][0], True)]

    prose: list[str] = []
    kept: list[tuple[str, bool]] = []
    for line, fresh in marked:
        if _RETIRED_WRITE_EXAMPLE.match(line):
            above = kept[-1] if kept else None
            if above and not above[1] and _is_prose(above[0]):
                prose.append(f"`{above[0].strip()}`, above the dropped `{line.strip()}`")
            continue
        kept.append((line, fresh))
    for index, (line, fresh) in enumerate(kept):
        stripped = line.strip()
        if stripped.startswith("#") and RETIRED_WRITES_LEAF in stripped:
            prose.append(f"`{stripped}`")
        elif rewrote and not fresh and _TIER_KEY_LINE.match(line):
            first = index
            while first and not kept[first - 1][1] and _is_prose(kept[first - 1][0]):
                first -= 1
            if first < index:
                prose.append(f"the comment from `{kept[first][0].strip()}` down to `{stripped}`")
    if prose:
        unique = list(dict.fromkeys(prose))
        steps.append(
            f"{rel}: comments written for the retired `{RETIRED_WRITES_LEAF}` keys "
            f"remain; reword them for `{_TIER_KEY}` (`allowed` or `never`): " + "; ".join(unique)
        )
    return "".join(line for line, _fresh in kept)


def _is_prose(line: str) -> bool:
    """A whole-line comment with words in it (not a ``#`` spacer, not a key line)."""
    stripped = line.strip()
    if not stripped.startswith("#"):
        return False
    words = stripped.lstrip("#").strip()
    return bool(words) and not _COMMENTED_KEY.match(words)


#: A commented-out key line (``control_system.connector.epics.timeout_s: 5.0``).
_COMMENTED_KEY = re.compile(r"^[\w\-]*[._][\w.\-]*:(\s|$)")


def _tier_pins(config: Any) -> list[tuple[str, Any, Any]]:
    """``(label, container, key)`` of every place *config* names a tier, new spelling.

    ``default_tier``, ``users[].tier`` and ``authorization.roles.<r>.tier``,
    whichever way each is spelled (dotted, nested, mixed).
    """
    pins: list[tuple[str, Any, Any]] = []
    depth = len(_WEB_TERMINALS)

    def walk(mapping: Any, prefix: tuple[str, ...]) -> None:
        for key, value in mapping.items():
            if not isinstance(key, str):
                continue
            path = prefix + tuple(key.split("."))
            if path[:depth] != _WEB_TERMINALS:
                if _WEB_TERMINALS[: len(path)] == path and isinstance(value, dict):
                    walk(value, path)
                continue
            rel = path[depth:]
            if not rel:
                if isinstance(value, dict):
                    walk(value, path)
            elif rel == ("default_tier",):
                pins.append((f"{_WT_LABEL}.default_tier", mapping, key))
            elif rel == ("users",) and isinstance(value, list):
                for entry in value:
                    if isinstance(entry, dict) and "tier" in entry:
                        label = f"{_WT_LABEL}.users[{entry.get('name')}].tier"
                        pins.append((label, entry, "tier"))
            elif rel[0] == "authorization" and (len(rel) < 2 or rel[1] == "roles"):
                if len(rel) == 4 and rel[3] == "tier":
                    pins.append((f"{_WT_LABEL}.authorization.roles.{rel[2]}.tier", mapping, key))
                elif len(rel) < 4 and isinstance(value, dict):
                    walk(value, path)

    if isinstance(config, dict):
        walk(config, ())
    return pins


def _roster_container(config: Any) -> tuple[Any, str] | None:
    """``(container, key)`` of the roster's ``users`` list."""
    for container, key in _locate(config, ("modules", "web_terminals", "users")):
        if isinstance(container[key], list):
            return container, key
    return None


def _move_users_to_shared(
    config: Any, apps: dict[str, tuple[str, str]], preset: _PresetRoster
) -> list[str]:
    """Take every user pinned to a migrated app off the roster; list the app in ``shared:``.

    Args:
        config: The profile's ``config:`` mapping, round-trip loaded.
        apps: ``{tier name users pin: (app name, bundled app it was made from)}``.
        preset: The bundled deployment preset's comments.

    Returns:
        The names of the users removed.
    """
    located = _roster_container(config)
    if located is None:
        return []
    container, users_key = located
    users = container[users_key]
    column = _item_column(users, _key_column(container, users_key, 0) + 2)
    removed: list[str] = []
    order: list[str] = []
    bundled: dict[str, str] = dict(apps.values())
    for index in reversed(range(len(users))):
        entry = users[index]
        tier = entry.get("tier") if isinstance(entry, dict) else None
        if tier not in apps:
            continue
        removed.append(str(entry.get("name")))
        order.append(apps[tier][0])
        pred = _last_slot(users, index - 1) if index else None
        _drop_node(users, index, pred, column)
    removed.reverse()
    order = list(dict.fromkeys(reversed(order)))
    if not order:
        return removed

    shared_key = users_key.rsplit(".", 1)[0] + ".shared" if "." in users_key else "shared"
    key_column = _key_column(container, users_key, 0)
    if shared_key not in container:
        container.insert(list(container.keys()).index(users_key) + 1, shared_key, CommentedSeq())
        seq = container[shared_key]
        seq.extend(order)
        _place_after(
            _last_slot(container, users_key),
            container,
            shared_key,
            key_column,
            preset.shared_lead,
        )
    else:
        from osprey.deployment.web_terminals.roster import shared_app_name

        seq = container[shared_key]
        present = {shared_app_name(item) for item in seq}
        fresh = [name for name in order if name not in present]
        for offset, name in enumerate(fresh):
            seq.insert(offset, name)
        order = fresh
    last = len(seq) - 1
    for index, name in enumerate(order):
        comment = preset.shared_items.get(bundled.get(name, name))
        if comment is None:
            continue
        text, column_at = comment
        slot = (seq.ca.items, index, 0)
        rest = _split_eol(_get_tail(slot)[0])[1] if index == last else ""
        _set_tail(slot, text + "\n" + rest, column_at)
    return removed


def _rename_apps_groups(config: Any) -> bool:
    """Respell every ``landing.groups`` entry ``type: apps`` as ``type: shared``, in place.

    The loader refuses the retired spelling; rewriting it here is also what
    keeps a rewritten deployment from showing two sections of shared cards
    once :func:`_ensure_shared_group` runs.
    """
    renamed = False
    for container, key in _locate(config, ("modules", "web_terminals", "landing", "groups")):
        groups = container[key]
        for group in groups if isinstance(groups, list) else []:
            if isinstance(group, dict) and group.get("type") == _RETIRED_SHARED_GROUP_TYPE:
                group["type"] = _SHARED_GROUP_TYPE
                renamed = True
    return renamed


def _ensure_shared_group(config: Any, preset: _PresetRoster) -> bool:
    """Give an explicit ``landing.groups`` the section ``shared:`` cards show in."""
    for container, key in _locate(config, ("modules", "web_terminals", "landing", "groups")):
        groups = container[key]
        if not isinstance(groups, list) or not groups:
            continue
        if any(
            isinstance(g, dict)
            and g.get("type") in (_SHARED_GROUP_TYPE, _RETIRED_SHARED_GROUP_TYPE)
            for g in groups
        ):
            return False
        group = CommentedMap()
        for name, value in (preset.shared_group or {"type": _SHARED_GROUP_TYPE}).items():
            group[name] = value
        column = _item_column(groups, 0)
        pred = _last_slot(groups, len(groups) - 1)
        groups.append(group)
        _place_after(pred, groups, len(groups) - 1, column, preset.shared_group_lead)
        return True
    return False


def _floor_met(spec: str) -> bool:
    """True when *spec* already admits no release older than the schema floor."""
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion, Version

    try:
        floor = Version(_PROFILE_SCHEMA_MIN_OSPREY)
        lows = [
            Version(s.version)
            for s in SpecifierSet(spec)
            if s.operator in (">=", ">", "==", "~=", "===")
        ]
    except (InvalidSpecifier, InvalidVersion):
        return False
    return any(low >= floor for low in lows)


def _restamp_floor(document: Any) -> None:
    """Raise ``requires_osprey_version`` to the schema floor; never lower it."""
    key = "requires_osprey_version"
    stamp = f">={_PROFILE_SCHEMA_MIN_OSPREY}"
    old = document.get(key)
    if isinstance(old, str):
        if not _floor_met(old):
            document[key] = type(old)(stamp)
    else:
        from osprey.utils.config_writer import anchored_put

        anchored_put(document, key, stamp)


# ─────────────────────────────────────────────────────────────────────────────
# Files
# ─────────────────────────────────────────────────────────────────────────────


#: How long one git call of the rewrite may take. A git that does not answer
#: (a stale ``.git/index.lock``, a hung credential or filesystem) stops the
#: rewrite with a refusal instead of holding ``osprey init --revalidate`` open.
_GIT_TIMEOUT_S = 30.0


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=_GIT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as e:
        raise BuildProfileError(
            f"git did not answer within {_GIT_TIMEOUT_S:g} s (git {args[0]} in {root}). "
            "Check the repository, a stale .git/index.lock stops git, "
            "and run `osprey init --revalidate` again."
        ) from e


def _tracked(root: Path, rel: str) -> bool:
    result = _git(root, "ls-files", "--error-unmatch", rel)
    return result.returncode == 0


def _refuse_dir_clash(root: Path) -> None:
    """Refuse when a retired layer directory and its successor hold a file of the same name."""
    for retired, successor in RETIRED_LAYER_DIRS.items():
        source, target = root / retired, root / successor
        if not (source.is_dir() and target.is_dir()):
            continue
        clashes = sorted(p.name for p in source.iterdir() if (target / p.name).exists())
        if clashes:
            raise BuildProfileError(
                f"{retired}/ and {successor}/ both hold "
                f"{', '.join(clashes)}; keep one of each and run `osprey init --revalidate` again."
            )


def _refuse_non_login_files(root: Path) -> None:
    """Refuse a file in a retired layer directory that is not a login file.

    The directory's files move into its successor, and every file there is
    read as a login (:func:`~osprey.cli.profile_root.layer_files`), so a README
    or any other document moved with them would leave a repo the build refuses.
    A dot-file is not read as a login and moves with the rest.
    """
    for retired, successor in RETIRED_LAYER_DIRS.items():
        source = root / retired
        if not source.is_dir():
            continue
        strays = sorted(
            f"{retired}/{p.name}"
            for p in source.iterdir()
            if not p.name.startswith(".") and not (p.is_file() and p.suffix == ".yml")
        )
        if strays:
            raise BuildProfileError(
                f"{', '.join(strays)} is not a login file, and {successor}/ holds login "
                f"files only; move it out of {retired}/ and run `osprey init --revalidate` "
                "again."
            )


def _extends_parents(root: Path, documents: dict[str, Any]) -> dict[str, tuple[str, Any]]:
    """Every ``extends:`` parent *documents* reach inside the repo, by repo-relative path.

    Each is ``(text, round-trip document)``, followed through its own
    ``extends:``. A bundled preset is not the deployment's to rewrite, and a
    parent outside the repo is refused by the build as such.
    """
    from .build_profile_presets import _preset_exists

    anchor = root.resolve()
    parents: dict[str, tuple[str, Any]] = {}
    pending = list(documents.items())
    while pending:
        rel, doc = pending.pop()
        base = doc.get("extends") if isinstance(doc, dict) else None
        if not isinstance(base, str) or _preset_exists(base) is not None:
            continue
        path = (anchor / PurePosixPath(rel).parent / base).resolve()
        if not (path.is_file() and path.is_relative_to(anchor)):
            continue
        parent_rel = path.relative_to(anchor).as_posix()
        if parent_rel in documents or parent_rel in parents:
            continue
        text = path.read_text(encoding="utf-8")
        parent = _load_text(text, parent_rel)
        parents[parent_rel] = (text, parent)
        pending.append((parent_rel, parent))
    return parents


def _git_move(root: Path, old: str, new: str) -> None:
    """Move *old* to *new* (repo-relative), by ``git mv`` when git tracks it."""
    if not (_tracked(root, old) and _git(root, "mv", old, new).returncode == 0):
        (root / old).rename(root / new)


def _move_retired_layer_dir(root: Path) -> list[str]:
    """Each retired layer directory → its successor, by ``git mv`` when git tracks the files."""
    _refuse_dir_clash(root)
    moved: list[str] = []
    for retired, successor in RETIRED_LAYER_DIRS.items():
        source = root / retired
        if not source.is_dir():
            continue
        target = root / successor
        files = sorted(p for p in source.iterdir())
        tracked = _tracked(root, retired)
        if not target.exists():
            if not (tracked and _git(root, "mv", retired, successor).returncode == 0):
                source.rename(target)
        else:
            for path in files:
                rel = f"{retired}/{path.name}"
                if not (
                    tracked and _git(root, "mv", rel, f"{successor}/{path.name}").returncode == 0
                ):
                    path.rename(target / path.name)
            if source.exists() and not any(source.iterdir()):
                source.rmdir()
        moved += [p.name for p in files]
    return moved


@dataclass(frozen=True)
class _RootPlan:
    """How the deployment's root entries reach their current paths.

    Attributes:
        moves: The moves made here, in the deployment's own repository, in
            the order :func:`osprey.repo_retired.find_retired_root` reports.
        line_edits: The line edits that follow the moves, each naming its
            file at its path once the moves are done.
        line_deletes: The ``data:`` profile lines deleted after the moves,
            each naming its file at its path once the moves are done.
        originals: The text of each edited file before the rewrite, by that
            path, repo-relative.
        deletes: What is removed with the moves (stale generated copies at
            the root, the shipped data README, what is pruned from a
            dissolved directory), repo-relative.
        elsewhere_moves: The moves of every source in another repository,
            left to the person.
        elsewhere_steps: The commands that make *elsewhere_moves*, which run
            before any step that reads the tree where the moves leave it.
        manual_steps: The leftovers to place, the host steps and what to
            check by hand.
    """

    moves: tuple[Move, ...] = ()
    line_edits: tuple[LineEdit, ...] = ()
    line_deletes: tuple[LineDelete, ...] = ()
    originals: dict[str, str] = field(default_factory=dict)
    deletes: tuple[str, ...] = ()
    elsewhere_moves: tuple[Move, ...] = ()
    elsewhere_steps: tuple[str, ...] = ()
    manual_steps: tuple[str, ...] = ()

    def source(self, rel: str) -> str:
        """Where *rel*, a repo-relative path once the moves are done, is before them."""
        return source_of(rel, self.moves)

    def before_trees(self) -> list[str]:
        """Every path the rewrite moves, edits or deletes, where it is before the rewrite."""
        edited = (self.source(rel) for rel in self.originals)
        return [*(move.old for move in self.moves), *edited, *self.deletes]

    def after_trees(self) -> list[str]:
        """Every path the rewrite moves or edits, where it is after the rewrite."""
        return [*(move.new for move in self.moves), *self.originals]


def _plan_retired(
    root: Path, documents: dict[str, Any], parents: Mapping[str, Any]
) -> tuple[_RootPlan, _FacilityPlan]:
    """Plan the migration off every retired path: the root entries, then each facility tree.

    One :func:`osprey.repo_retired.plan_retired` per facility root
    ``profile.yml`` or a variant overlay builds from; the facility half of
    each is read as the root moves leave the tree. *parents* are the documents
    the profile extends inside the repo, by path.

    Raises:
        BuildProfileError: A file is present at a retired path and at its
            successor; nothing has been written.
    """
    plans = [plan_retired(root, roots) for roots in _facility_roots(root, documents)]
    if not plans:
        plans = [plan_retired(root)]
    root_plan = _plan_root(plans[0].layout)
    facilities = [
        (plan.facility_roots, plan.facility)
        for plan in plans
        if plan.facility_roots is not None and plan.facility is not None
    ]
    configs = _resolved_configs(root, documents, parents)
    return root_plan, _plan_facility(
        root,
        plans[0].layout,
        facilities,
        root_plan.elsewhere_moves,
        start_set_open=_start_set_open(documents, configs),
        start_set_listed=_start_set_listed(configs),
        simulated=_simulated_everywhere(configs),
    )


def _plan_root(layout: RetiredRoot) -> _RootPlan:
    """Plan the move of every root entry *layout* finds still at a retired root path.

    A source in the deployment's git repository (or, without one, in no
    repository) is moved here. A source in another repository (a nested
    repository, a submodule) is left as it is, and the commands that move it
    become manual steps. What lies in a dissolved directory that no move
    takes is listed to place by hand, never moved.

    Raises:
        BuildProfileError: A file is present at a retired root path and at
            its successor; nothing has been written.
    """
    if layout.empty:
        return _RootPlan()
    deployment = layout.root
    if layout.clashes:
        named = "; ".join(
            f"{_shown(clash.old, deployment)} and {_shown(clash.new, deployment)}"
            for clash in layout.clashes
        )
        raise BuildProfileError(
            f"These files are present at a retired root path and at its successor: {named}. "
            f"Keep one of each, delete the other, and run `osprey init --revalidate` again."
        )
    top = repository_root(deployment)
    here: list[Move] = []
    there: list[Move] = []
    for move in layout.moves:
        source = deployment / move.old
        directory = source if source.is_dir() else source.parent
        (here if repository_root(directory) == top else there).append(move)
    plan = _RootPlan(moves=tuple(here))
    originals: dict[str, str] = {}
    changed = [change.file for change in layout.line_edits]
    changed += [change.file for change in layout.line_deletes]
    for file in changed:
        rel = file.relative_to(deployment).as_posix()
        if rel not in originals:
            originals[rel] = (deployment / plan.source(rel)).read_text(encoding="utf-8")
    elsewhere_steps: list[str] = []
    if there:
        elsewhere = ", ".join(str(deployment / move.old) for move in there)
        elsewhere_steps.append(
            f"# {elsewhere} lies in another repository and still holds sources at retired "
            f"root paths; nothing there was moved. Run these commands to move them:"
        )
        elsewhere_steps.extend(render_script(there, (), ()))
    manual: list[str] = []
    manual.extend(leftover_lines(layout.leftovers, layout.data_root))
    if layout.host_steps:
        manual.append("# Host steps, once the files moved:")
        manual.extend(f"#   {step}" for step in layout.host_steps)
    if layout.check_by_hand:
        manual.append("# Check by hand; the paths inside these are not rewritten:")
        manual.extend(f"#   {item}" for item in layout.check_by_hand)
    return replace(
        plan,
        line_edits=layout.line_edits,
        line_deletes=layout.line_deletes,
        originals=originals,
        deletes=(*layout.shipped, *layout.deletes),
        elsewhere_moves=tuple(there),
        elsewhere_steps=tuple(elsewhere_steps),
        manual_steps=tuple(manual),
    )


@contextmanager
def _reading(root: Path, plan: _RootPlan, rels: Iterable[str]) -> Iterator[Path]:
    """*root*, or the view of *rels* once *plan*'s moves are done when it moves anything."""
    if not plan.moves:
        yield root
        return
    with after_moves_view(root, plan.moves, rels) as view:
        yield view


def _make_moves(root: Path, moves: Iterable[Move]) -> dict[str, str]:
    """Make *moves* inside the repo at *root*; every moved file's old → new path.

    Paths are repo-relative, whatever root each move is relative to.
    Successor parents are created first; a directory a move leaves empty is
    removed, deepest first, up to the move's own root.
    """
    deployment = root.resolve()
    renamed: dict[str, str] = {}
    emptied: list[Path] = []
    for move in moves:
        base = move.root.resolve()
        source, target = base / move.old, base / move.new
        old_rel = source.relative_to(deployment).as_posix()
        new_rel = target.relative_to(deployment).as_posix()
        if source.is_dir():
            for path in sorted(p for p in source.rglob("*") if p.is_file()):
                inner = path.relative_to(source).as_posix()
                renamed[f"{old_rel}/{inner}"] = f"{new_rel}/{inner}"
        else:
            renamed[old_rel] = new_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        _git_move(root, old_rel, new_rel)
        for directory in move.vacated():
            if directory not in emptied:
                emptied.append(directory)
    for directory in sorted(emptied, key=lambda path: len(path.parts), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    return renamed


def _apply_root_edits(
    root: Path, plan: _RootPlan, renamed: dict[str, str], steps: list[str]
) -> None:
    """Make *plan*'s line edits and line deletes on the files as the rest of the rewrite left them.

    Each change lands on the line its original line became: the rewrite keeps
    a line it does not change, so the two texts are matched line by line. An
    edit whose line the rewrite changed, or whose file it removed, is left to
    do by hand; a line to delete that no longer reads so is kept.
    """
    deployment = root.resolve()
    by_file: dict[str, tuple[list[LineEdit], list[LineDelete]]] = {}
    for edit in plan.line_edits:
        by_file.setdefault(edit.file.relative_to(deployment).as_posix(), ([], []))[0].append(edit)
    for delete in plan.line_deletes:
        rel = delete.file.relative_to(deployment).as_posix()
        by_file.setdefault(rel, ([], []))[1].append(delete)
    for rel, (edits, deletes) in by_file.items():
        path = root / renamed.get(rel, rel)
        if not path.is_file():
            steps.extend(
                f"{rel}:{edit.line}: change `{edit.old.strip()}` to `{edit.new.strip()}`"
                for edit in edits
            )
            steps.extend(f"{rel}:{gone.line}: delete `{gone.text.strip()}`" for gone in deletes)
            continue
        original = plan.originals[rel].splitlines(keepends=True)
        current = path.read_text(encoding="utf-8").splitlines(keepends=True)
        kept = {
            block.a + offset: block.b + offset
            for block in difflib.SequenceMatcher(
                None, original, current, autojunk=False
            ).get_matching_blocks()
            for offset in range(block.size)
        }
        changed = False
        for edit in edits:
            at = kept.get(edit.line - 1)
            if at is None or current[at].rstrip("\r\n") != edit.old:
                steps.append(
                    f"{rel}:{edit.line}: change `{edit.old.strip()}` to `{edit.new.strip()}`"
                )
                continue
            current[at] = edit.new + current[at][len(edit.old) :]
            changed = True
        dropped: set[int] = set()
        for gone in deletes:
            at = kept.get(gone.line - 1)
            if at is None or current[at].rstrip("\r\n") != gone.text:
                steps.append(f"{rel}:{gone.line}: delete `{gone.text.strip()}`")
                continue
            dropped.add(at)
        if dropped:
            current = [line for at, line in enumerate(current) if at not in dropped]
            changed = True
        if changed:
            path.write_text("".join(current), encoding="utf-8")


def _apply_root_deletes(root: Path, plan: _RootPlan) -> None:
    """Remove *plan*'s deletes, by ``git rm`` when git tracks them, then each directory they leave empty.

    Every directory above a deleted path, up to the deployment, and each
    dissolved directory is removed when empty, deepest first, as the printed
    block's ``rmdir`` lines do.
    """
    parents: list[PurePosixPath] = [PurePosixPath(name) for name in dissolved_names()]
    for rel in plan.deletes:
        for ancestor in PurePosixPath(rel).parents:
            if ancestor != PurePosixPath(".") and ancestor not in parents:
                parents.append(ancestor)
    for rel in plan.deletes:
        if _tracked(root, rel) and _git(root, "rm", "-r", "-q", "--", rel).returncode == 0:
            continue
        path = root / rel
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    for parent in sorted(parents, key=lambda path: len(path.parts), reverse=True):
        directory = root / parent
        if directory.is_dir() and not directory.is_symlink() and not any(directory.iterdir()):
            directory.rmdir()


@dataclass(frozen=True)
class _FacilityPlan:
    """How the deployment's facility trees reach their current layout.

    Attributes:
        moves: The moves made here, in the deployment's own repository.
        deck_edits: The ``deck:`` values rewritten here, after the moves.
        key_edits: The behaviour keys renamed here, after the moves and deck edits.
        wiring: The facility directories whose wiring is rewritten here, one
            record per quantity, after everything else.
        scenarios: Each rewritten scenario's new text, by its path once the
            moves are done, written after ``profile.yml``.
        start_set: The scenarios whose ``start: true`` the rewrite removed, for
            ``profile.yml`` to list.
        trees: Each facility root the moves or edits touch, relative to the
            deployment, whose files the diff covers.
        manual_steps: The commands for every tree in another repository, and
            each scenario entry the tree does not decide.
    """

    moves: tuple[Move, ...] = ()
    deck_edits: tuple[LineEdit, ...] = ()
    key_edits: tuple[KeyRename, ...] = ()
    trees: tuple[str, ...] = ()
    manual_steps: tuple[str, ...] = ()
    wiring: tuple[Path, ...] = ()
    scenarios: dict[Path, str] = field(default_factory=dict)
    start_set: tuple[str, ...] = ()


def _facility_roots(root: Path, documents: dict[str, Any]) -> list[FacilityRoots]:
    """The facility roots ``profile.yml`` and each variant overlay build from.

    An overlay's ``data:`` and ``machine:`` replace the profile's, as the build
    merges them. A document whose roots the build would refuse (an overlapping
    or missing machine root) names no roots here; the build reports it.
    """
    from osprey_facility.errors import FacilityError

    from .build_profile_model import BuildProfile

    base = documents[PROFILE_FILENAME]
    found: list[FacilityRoots] = []
    for document in documents.values():
        machine = document["machine"] if "machine" in document else base.get("machine")
        try:
            roots = BuildProfile(name="", machine=machine).resolved_facility_roots(root)
        except FacilityError:
            continue
        if roots not in found:
            found.append(roots)
    return found


def _move_in_copy(copy: Path, moves: Iterable[Move]) -> None:
    """Make *moves* in a scratch copy of the tree they are planned for."""
    for move in moves:
        target = copy / move.new
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(copy / move.old, target)


def _edited_copy(source: Path, directory: Path, found: RetiredLayout, scratch: str) -> Path:
    """A scratch copy of the tree at *source* with *found*'s moves and edits made in it.

    *directory* is where the tree lies after the root moves, which is where
    *found* names its files.
    """

    def inside(path: Path) -> Path | None:
        resolved = path.resolve()
        return resolved.relative_to(directory) if resolved.is_relative_to(directory) else None

    copy = Path(scratch) / directory.name
    # An editor's lock file is a link to nowhere.
    shutil.copytree(source, copy, ignore_dangling_symlinks=True)
    _move_in_copy(copy, [move for move in found.moves if move.root.resolve() == directory])
    for edit in found.deck_edits:
        if (rel := inside(edit.file)) is not None:
            _splice_deck_values(copy / rel, [edit])
    for rename in found.key_edits:
        if (rel := inside(rename.file)) is not None:
            text = (copy / rel).read_text(encoding="utf-8")
            (copy / rel).write_text(rename.apply(text), encoding="utf-8")
    return copy


def _planned_wiring(source: Path, directory: Path, found: RetiredLayout) -> Rewrite | None:
    """What the wiring rewrite does to a tree once its moves and edits are made.

    The rewrite reads a tree where its files lie after the moves and as the
    edits leave them, and the plan is made before any of them. With either
    pending it is worked out on a copy of *source*, where the tree lies now,
    that has them made (:func:`_edited_copy`), so a problem in a file still
    at a retired path stops the run before anything is written, and a record
    the tree can only be read for after an edit is planned with the rest.

    Returns:
        The planned rewrite, or ``None`` for a tree with no wiring record of
        the earlier form.
    """
    if found.empty or not source.is_dir():
        return rewrite_wiring(source, write=False) if old_form_files(source) else None
    with tempfile.TemporaryDirectory() as scratch:
        copy = _edited_copy(source, directory, found, scratch)
        return rewrite_wiring(copy, write=False) if old_form_files(copy) else None


def _planned_scenarios(
    source: Path,
    directory: Path,
    found: RetiredLayout,
    *,
    starts: bool,
    listed: frozenset[str],
    simulated: frozenset[str] | None,
) -> ScenarioRewrite:
    """What the scenario rewrite does to a tree once every other step of it is made.

    The rewrite reads a tree that builds, so it is worked out on a copy of
    *source*, where the tree lies now, with the moves, edits and wiring rewrite
    of *directory*, where it lies after the root moves, made in the copy.
    """
    with tempfile.TemporaryDirectory() as scratch:
        copy = _edited_copy(source, directory, found, scratch)
        rewrite_wiring(copy)
        return rewrite_scenarios(
            copy, starts=starts, listed=listed, simulated=simulated, write=False
        )


def _resolved_configs(
    root: Path, documents: dict[str, Any], parents: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The ``config:`` tree of ``profile.yml`` alone and under each variant overlay.

    Each is merged as the build merges it, over the *parents* the profile
    extends inside the repo and the bundled preset below them. The parents are
    the documents this run holds, which may still state a key the build refuses.
    """
    from .build_profile_archiver import _expand_dotted
    from .build_profile_merge import _deep_merge, _resolve_extends
    from .build_profile_presets import _preset_exists

    profile = _plain(documents[PROFILE_FILENAME])
    configs = []
    for rel, overlay in documents.items():
        own = profile if rel == PROFILE_FILENAME else _deep_merge(profile, _plain(overlay))
        layers = {name: _plain(parent) for name, parent in parents.items()}
        layers[PROFILE_FILENAME] = own
        chain = _extends_chain(root, PROFILE_FILENAME, layers)
        merged: dict[str, Any] = {}
        preset = layers[chain[0]].get("extends")
        if isinstance(preset, str) and _preset_exists(preset) is not None:
            merged = _resolve_extends({"extends": preset}, root / PROFILE_FILENAME)
        for name in chain:
            merged = _deep_merge(merged, layers[name])
        configs.append(_expand_dotted(merged.get("config")))
    return configs


def _resolved(config: Any, dotted: str) -> Any:
    """What a resolved ``config:`` tree states at *dotted*; ``None`` where it states nothing."""
    home = _config_home(config, dotted)
    return None if home is None else home[0][home[1]]


def _start_set_open(documents: dict[str, Any], configs: Sequence[dict[str, Any]]) -> bool:
    """Whether ``profile.yml`` alone can take the start set the facility's marks named.

    It can when it resolves to none, or to the ``null`` that made way for the
    marks, and no variant overlay states one of its own.
    """
    if not isinstance(documents[PROFILE_FILENAME].get("config"), dict):
        return False
    return all(_resolved(config, DEFAULT_SCENARIOS_KEY) is None for config in configs) and not any(
        _config_home(overlay.get("config"), DEFAULT_SCENARIOS_KEY)
        for rel, overlay in documents.items()
        if rel != PROFILE_FILENAME
    )


def _start_set_listed(configs: Sequence[dict[str, Any]]) -> frozenset[str]:
    """The scenarios the start set lists for ``profile.yml`` and for every variant overlay."""
    stated = [_resolved(config, DEFAULT_SCENARIOS_KEY) for config in configs]
    lists = [frozenset(map(str, names)) if isinstance(names, list) else None for names in stated]
    named = [names for names in lists if names is not None]
    return frozenset.intersection(*named) if len(named) == len(lists) else frozenset()


def _put_start_set(document: Any, names: Sequence[str]) -> None:
    """List *names* as the start set of ``profile.yml``, where it stated none."""
    config = document["config"]
    listed = CommentedSeq(names)
    listed.fa.set_flow_style()
    home = _config_home(config, DEFAULT_SCENARIOS_KEY)
    if home is None:
        _put_leaf(config, DEFAULT_SCENARIOS_KEY, listed, None)
    else:
        home[0][home[1]] = listed


def _simulated_everywhere(configs: Sequence[dict[str, Any]]) -> frozenset[str] | None:
    """The models ``profile.yml`` and every variant overlay simulate; ``None`` for all of them."""
    stated = [_resolved(config, SIMULATION_MODELS_KEY) for config in configs]
    named = [frozenset(map(str, models)) for models in stated if isinstance(models, list)]
    return frozenset.intersection(*named) if named else None


def _plan_facility(
    root: Path,
    layout: RetiredRoot,
    facilities: Sequence[tuple[FacilityRoots, RetiredLayout]],
    root_elsewhere: Sequence[Move] = (),
    *,
    start_set_open: bool = False,
    start_set_listed: frozenset[str] = frozenset(),
    simulated: frozenset[str] | None = None,
) -> _FacilityPlan:
    """Plan the move of every facility tree the deployment builds from off its retired paths.

    Each of *facilities* (the roots, and what the tree at them holds) names
    its paths where they lie once *layout*'s root moves are done; which
    repository a tree is in is decided where it lies now. A tree inside the
    deployment and in its git repository (or, without one, in no repository)
    is moved here, after the root moves. Any other tree (a mounted machine
    repository, a submodule) is left as it is, and the commands that move it
    become manual steps. Those commands run after the ones that make
    *root_elsewhere*, the root moves left to the person, and each is chosen
    where its source lies before them.

    *start_set_open*, *start_set_listed* and *simulated* are what the profile
    documents state of the simulator (:func:`_start_set_open`,
    :func:`_start_set_listed`, :func:`_simulated_everywhere`).

    Raises:
        BuildProfileError: A file is present at a retired path and at its
            successor; nothing has been written.
    """
    deployment = root.resolve()
    top = repository_root(deployment)
    ours: dict[Path, bool] = {}

    def now(directory: Path) -> Path:
        resolved = directory.resolve()
        if not resolved.is_relative_to(deployment):
            return resolved
        return deployment / source_of(resolved.relative_to(deployment).as_posix(), layout.moves)

    def is_ours(directory: Path) -> bool:
        resolved = directory.resolve()
        if resolved not in ours:
            ours[resolved] = (
                resolved.is_relative_to(deployment) and repository_root(now(resolved)) == top
            )
        return ours[resolved]

    here: list[Move] = []
    there: list[Move] = []
    edits_here: list[LineEdit] = []
    edits_there: list[LineEdit] = []
    keys_here: list[KeyRename] = []
    keys_there: list[KeyRename] = []
    seen_keys: set[tuple[Path, str]] = set()
    clashes: list[Clash] = []
    trees: list[str] = []
    elsewhere: list[str] = []
    seen_moves: set[tuple[Path, str]] = set()
    seen_edits: set[tuple[Path, int]] = set()
    wiring_here: list[Path] = []
    wiring_there: list[Path] = []
    wiring_problems: list[str] = []
    wiring_devices: list[str] = []
    wiring_relaid: list[str] = []
    wiring_lost: list[str] = []
    wiring_setpoints: list[str] = []
    wiring_conflicts: list[str] = []
    wiring_rewritten = False
    scenario_trees: list[tuple[Path, RetiredLayout]] = []
    scenarios_there: list[Path] = []
    for roots, found in facilities:
        machine = roots.machine.resolve()
        planned_trees = [*scenarios_there, *(tree for tree, _found in scenario_trees)]
        if machine not in planned_trees and old_form_keys(now(machine)):
            if is_ours(machine):
                scenario_trees.append((machine, found))
            else:
                scenarios_there.append(machine)
        clashes.extend(clash for clash in found.clashes if clash not in clashes)
        for directory in dict.fromkeys((roots.machine.resolve(), roots.content.resolve())):
            if directory in wiring_here or directory in wiring_there:
                continue
            planned = _planned_wiring(now(directory), directory, found)
            if planned is None:
                continue
            wiring_problems.extend(f"{now(directory)}: {problem}" for problem in planned.problems)
            wiring_devices.extend(
                f"#   {device} holds {', '.join(planned.held[device])}"
                for device in planned.devices
            )
            wiring_rewritten = wiring_rewritten or bool(planned.files)
            wiring_relaid.extend(f"#   {now(directory) / rel}" for rel in planned.relaid)
            wiring_setpoints.extend(f"#   {now(directory) / line}" for line in planned.setpoints)
            wiring_conflicts.extend(f"#   {now(directory) / line}" for line in planned.conflicts)
            wiring_lost.extend(
                f"#   {now(directory) / rel} {comment}"
                for rel, comments in planned.lost.items()
                for comment in comments
            )
            if is_ours(directory):
                wiring_here.append(directory)
                _append_tree(trees, directory, deployment)
            else:
                wiring_there.append(directory)
        for move in found.moves:
            key = (move.root.resolve(), move.old)
            if key in seen_moves:
                continue
            seen_moves.add(key)
            if is_ours(move.root):
                here.append(move)
                _append_tree(trees, move.root, deployment)
            else:
                there.append(move)
                _append_once(elsewhere, str(move.root.resolve()))
        for edit in found.deck_edits:
            at = (edit.file.resolve(), edit.line)
            if at in seen_edits:
                continue
            seen_edits.add(at)
            if is_ours(roots.machine):
                edits_here.append(edit)
                _append_tree(trees, roots.machine, deployment)
            else:
                edits_there.append(edit)
                _append_once(elsewhere, str(roots.machine.resolve()))
        for rename in found.key_edits:
            key = (rename.file.resolve(), rename.old)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if is_ours(roots.machine):
                keys_here.append(rename)
                _append_tree(trees, roots.machine, deployment)
            else:
                keys_there.append(rename)
                _append_once(elsewhere, str(roots.machine.resolve()))
    if clashes:
        named = "; ".join(
            f"{_shown(clash.old, deployment)} and {_shown(clash.new, deployment)}"
            for clash in clashes
        )
        raise BuildProfileError(
            f"These files are present at a retired facility path and at its successor: "
            f"{named}. Keep one of each, delete the other, and run "
            f"`osprey init --revalidate` again."
        )
    if wiring_problems:
        raise BuildProfileError(
            "The wiring of this deployment could not be rewritten to one record per "
            "quantity; nothing was changed: " + "; ".join(wiring_problems) + ". Rewrite "
            "those records by hand and run `osprey init --revalidate` again."
        )
    scenarios: dict[Path, str] = {}
    start_set: list[str] = []
    undecided: list[str] = []
    answering: list[str] = []
    scenarios_lost: list[str] = []
    conflicts: list[str] = []
    for directory, found in scenario_trees:
        done = _planned_scenarios(
            now(directory),
            directory,
            found,
            starts=start_set_open and len(facilities) == 1,
            listed=start_set_listed,
            simulated=simulated,
        )
        if done.texts:
            _append_tree(trees, directory, deployment)
        scenarios.update((directory / rel, text) for rel, text in done.texts.items())
        start_set.extend(done.started)
        conflicts.extend(
            f"#   {first} and {second}: {', '.join(shared)}"
            for (first, second), shared in done.conflicts.items()
        )
        for lines, by_file in (
            (undecided, done.problems),
            (answering, {rel: [", ".join(held)] for rel, held in done.answering.items()}),
            (scenarios_lost, done.lost),
        ):
            lines.extend(
                f"#   {_shown(directory / rel, deployment)}: {line}"
                for rel, held in by_file.items()
                for line in held
            )
    manual: list[str] = []
    if wiring_rewritten:
        manual.append(
            "# The wiring was rewritten to one record per quantity. The run read every new "
            "file back; it did not build the facility. Check that the build takes it:"
        )
        manual.append("osprey facility validate")
    if wiring_setpoints:
        manual.append(
            "# The wiring rewrite wrote `setpoint` on each of these records of several inputs, "
            "with what the record had before: its first input, or `null` for none:"
        )
        manual.extend(wiring_setpoints)
    if wiring_conflicts:
        manual.append(
            "# The build will stop with `wiring-conflict` at each of these: the record had the "
            "channel for its setpoint, and another record has it for its own. State "
            "`setpoint: null` on the record, or change the other, whichever the facility has:"
        )
        manual.extend(wiring_conflicts)
    if wiring_devices:
        manual.append(
            "# The wiring rewrite added a device for each wired channel that no layer placed. "
            "Rename one in records/devices.yaml where the facility has a better name:"
        )
        manual.extend(wiring_devices)
    if wiring_relaid:
        manual.append(
            "# The rewritten wiring records or fixes of these files were written out anew, "
            "because their copied text did not read back. Look in the diff for a comment "
            "inside one of them that is gone:"
        )
        manual.extend(wiring_relaid)
    if wiring_lost:
        manual.append(
            "# The wiring rewrite did not keep these comments: each stood inside a value it "
            "changed, on a key the record or fix no longer states, or on a fix that joined "
            "another. The line is the one of the file before the run; put each back where "
            "it belongs:"
        )
        manual.extend(wiring_lost)
    if elsewhere:
        manual.append(
            f"# {', '.join(elsewhere)} lies outside this deployment or in another repository "
            f"and still holds facility sources at retired paths; nothing there was moved. "
            f"Run these commands to move them:"
        )
        elsewhere_layout = RetiredLayout(tuple(there), tuple(edits_there), (), tuple(keys_there))
        manual.extend(move_script(elsewhere_layout, after=root_elsewhere))
    if undecided:
        manual.append(
            "# These scenarios state keys of an earlier form, and the facility does not decide "
            "what replaces them. Each file is as it was; rewrite it by hand:"
        )
        manual.extend(undecided)
    if answering:
        manual.append(
            "# These scenarios stopped a simulated server. They now list the channels it "
            "answered for as unreachable, but its own status and health addresses answer while "
            "the scenario is active, because no scenario can fault them. Correct a description "
            "that says otherwise:"
        )
        manual.extend(answering)
    if conflicts:
        manual.append(
            "# These scenarios could be active together before the rewrite and are refused "
            "together now, because both change what is listed. Activate one of each pair, or "
            "change what one of them states:"
        )
        manual.extend(conflicts)
    if scenarios_lost:
        manual.append(
            "# The scenario rewrite did not keep these comments. The line is the one of the "
            "file before the run; put each back where it belongs:"
        )
        manual.extend(scenarios_lost)
    for directory in wiring_there:
        manual.append(
            f"# {directory} lies outside this deployment or in another repository and still "
            f"states wiring one record per address; nothing there was rewritten. "
            f"Run this command to rewrite it:"
        )
        manual.append(f"python -m osprey_facility.wiring_rewrite {shlex.quote(str(directory))}")
    for directory in scenarios_there:
        manual.append(
            f"# {directory} lies outside this deployment or in another repository and still "
            f"states scenarios in an earlier form; nothing there was rewritten. Run this "
            f"command last. It reads every model as simulated and names what it cannot decide:"
        )
        manual.append(f"python -m osprey_facility.scenario_rewrite {shlex.quote(str(directory))}")
    return _FacilityPlan(
        tuple(here),
        tuple(edits_here),
        tuple(keys_here),
        tuple(trees),
        tuple(manual),
        tuple(wiring_here),
        scenarios,
        tuple(sorted(start_set)),
    )


def _then(first: dict[str, str], second: dict[str, str]) -> dict[str, str]:
    """Every file's old → new path across *first*'s moves, then *second*'s."""
    chained = {old: second.get(new, new) for old, new in first.items()}
    landed = set(first.values())
    chained.update((old, new) for old, new in second.items() if old not in landed)
    return chained


def _append_tree(trees: list[str], directory: Path, deployment: Path) -> None:
    _append_once(trees, directory.resolve().relative_to(deployment).as_posix())


def _append_once(items: list[str], item: str) -> None:
    if item not in items:
        items.append(item)


def _shown(path: Path, deployment: Path) -> str:
    """*path* relative to the deployment when inside it, else absolute."""
    resolved = path.resolve()
    return (
        resolved.relative_to(deployment).as_posix()
        if resolved.is_relative_to(deployment)
        else str(resolved)
    )


def _apply_facility(root: Path, plan: _FacilityPlan) -> dict[str, str]:
    """Make *plan*'s moves (:func:`_make_moves`), edits and wiring rewrite; every moved file's old → new path.

    The scenarios are left to the caller, which writes them after the profile
    that takes their start set.
    """
    renamed = _make_moves(root, plan.moves)
    by_file: dict[Path, list[LineEdit]] = {}
    for edit in plan.deck_edits:
        by_file.setdefault(edit.file, []).append(edit)
    for path, edits in by_file.items():
        _splice_deck_values(path, edits)
    for rename in plan.key_edits:
        rename.file.write_text(
            rename.apply(rename.file.read_text(encoding="utf-8")), encoding="utf-8"
        )
    for directory in plan.wiring:
        done = rewrite_wiring(directory)
        if done.problems:
            raise BuildProfileError(
                f"The wiring of {directory} could not be rewritten; nothing there was "
                f"changed: {'; '.join(done.problems)}. Rewrite those records by hand and "
                f"run `osprey init --revalidate` again."
            )
    return renamed


def _splice_deck_values(path: Path, edits: list[LineEdit]) -> None:
    """Rewrite each edit's value on its own line of *path*, leaving the rest of the text as it is."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    for edit in edits:
        line = lines[edit.line - 1]
        found = re.search(r"(?<![\w./-])" + re.escape(edit.old), line)
        if found is not None:
            lines[edit.line - 1] = line[: found.start()] + edit.new + line[found.end() :]
    path.write_text("".join(lines), encoding="utf-8")


def _tree_texts(root: Path, trees: Iterable[str]) -> dict[str, str]:
    """The text of every file at or under each of *trees*, by repo-relative path.

    A file that is not text stands for itself by its digest, so its move
    is reported like any other.
    """
    texts: dict[str, str] = {}
    for tree in trees:
        base = root / tree
        if base.is_file():
            paths: Iterable[Path] = [base]
        elif base.is_dir():
            paths = base.rglob("*")
        else:
            continue
        for path in paths:
            if path.is_file():
                rel = path.relative_to(root).as_posix()
                data = path.read_bytes()
                try:
                    texts[rel] = data.decode("utf-8")
                except UnicodeDecodeError:
                    texts[rel] = f"binary file, sha256 {hashlib.sha256(data).hexdigest()}\n"
    return texts


def _snapshot(root: Path) -> dict[str, str]:
    """The text of every file this rewrite may touch, by repo-relative path."""
    from .profile_conventions import (
        PER_USER_CONTEXT_DIRNAME,
        PROFILE_TRIGGERS_FILENAME,
        convention_source,
    )

    texts: dict[str, str] = {}
    candidates = [
        root / PROFILE_FILENAME,
        root / PROVIDERS_FILENAME,
        root / PROFILE_TRIGGERS_FILENAME,
    ]
    # `apps/` is not a layer directory, but its login files are moved from it.
    context_dir = convention_source(PER_USER_CONTEXT_DIRNAME)
    rules_dir = convention_source("rules")
    for dirname in (*LAYER_DIRNAMES, APPS_DIRNAME, VARIANT_DIRNAME, context_dir, rules_dir):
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


def _diff(
    before: dict[str, str], after: dict[str, str], renamed: dict[str, str]
) -> tuple[str, list[str]]:
    chunks: list[str] = []
    changed: list[str] = []
    origin = {new: old for old, new in renamed.items()}
    seen: set[str] = set()
    for rel in sorted(set(before) | set(after)):
        if rel in seen:
            continue
        if rel in after:
            old_rel = origin.get(rel, rel)
            seen.add(old_rel)
            old_text = before.get(old_rel, "")
            from_name = f"a/{old_rel}" if old_rel in before else "/dev/null"
        else:
            if rel in renamed and renamed[rel] in after:
                continue
            old_rel, old_text, from_name = rel, before[rel], f"a/{rel}"
        new_text = after.get(rel, "")
        to_name = f"b/{rel}" if rel in after else "/dev/null"
        if old_text == new_text and old_rel == rel:
            continue
        changed.append(rel)
        chunks.extend(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=from_name,
                tofile=to_name,
            )
        )
        if old_text == new_text:
            chunks.append(f"rename {from_name[2:]} => {rel}\n")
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


def _text_hash(text: str) -> str:
    """Hash of a layer file's text below its ``name:`` line, comments included.

    The header above ``name:`` carries the deployment's name, the emitting
    release and the preset hash; everything below is the preset's own text.
    """
    lines = text.splitlines(keepends=True)
    start = next((i + 1 for i, line in enumerate(lines) if line.startswith("name:")), 0)
    return "sha256:" + hashlib.sha256("".join(lines[start:]).encode("utf-8")).hexdigest()


def _put_knobs(text: str, rel: str, values: dict[str, Any]) -> str:
    """*text* with *values* set at the top of the layer file, right under its ``name:``."""
    document = _load_text(text, rel)
    if not isinstance(document, CommentedMap):
        raise BuildProfileError(f"{rel} is not a mapping")
    keys = list(document.keys())
    position = keys.index("name") + 1 if "name" in keys else 0
    pred = _last_slot(document, "name") if position else None
    fresh = [knob for knob in values if knob not in document]
    for knob, value in values.items():
        if knob in document:
            document[knob] = value
    for offset, knob in enumerate(fresh):
        document.insert(position + offset, knob, values[knob])
    if pred is not None and fresh:
        # What followed `name:` introduced the key after it; it still does.
        _place_after(pred, document, fresh[-1], 0, [])
    return _dump_text(document)


def _context_slot_empty(slot: Path) -> bool:
    return slot.is_dir() and all(p.name == ".gitkeep" for p in slot.iterdir())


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

#: The manual step when no preset this OSPREY ships can be read off the profile.
_NO_PRESET_STEP = (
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

    Three sources, most explicit first. ``--preset`` is the operator saying it.
    ``provenance.preset`` is what ``osprey init`` recorded, and it names the
    exact preset, so it outranks the retired ``app_template:`` key, which only
    ever named one of the packaged bundles. ``app_template:`` is the last
    resort, and the only source a profile emitted before ``provenance:``
    existed has.

    ``--preset`` does not fall through: a preset the operator named and this
    OSPREY does not ship — or a login, which is no deployment — is a
    refusal, not a reason to quietly fill from something else. The two
    file-borne sources DO fall through to each other, which is how a profile
    from a release that shipped a preset this one dropped still fills from its
    bundle; when neither names a shipped preset the answer is ``None``, and the
    caller leaves the fill for a run that names one.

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
        PRESET_DATA_BUNDLE_KEY,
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
    for value in (recorded, document.get(PRESET_DATA_BUNDLE_KEY)):
        if value and _normalize_preset_name(str(value)) in known:
            return _normalize_preset_name(str(value))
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
    emitter would have written is the honest one. A ``deviation_marker:`` key
    an earlier release honoured is dropped: nothing reads it any more. The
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
    from .build_profile_emit import _append_trailing, _drop_key_and_pre_comment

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
            # removed. The fill only ever wrote the `config:` keys of
            # profile.yml, so the rest is said, not written.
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
    under ``config:`` is not listed: the fill has always kept those as the
    operator's. With *switched* the saved copy is of the preset the repo
    followed before, and the lines do not say there is none.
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
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class _Layer:
    """One tier file the rewrite plans for."""

    origin: str
    """Repo-relative path before the rewrite."""
    rel: str
    """Repo-relative path after it."""
    text: str


#: The stand-in's connector type before it took the target's name.
_RETIRED_STANDIN_TYPE = "live_standin"


def _respell_segment(
    mapping: Any, target: tuple[str, ...], new_leaf: str, prefix: tuple[str, ...] = ()
) -> bool:
    """Respell the last segment of *target* as *new_leaf*, however the keys are written.

    A key may hold the whole path, part of it, or the path and more below it
    (``control_system.connector.live_standin.prefix``); the segment is renamed in
    whichever key spells it, keeping the key's position and comments.

    Returns:
        Whether a key was renamed.
    """
    if not isinstance(mapping, dict):
        return False
    renamed = False
    for key in list(mapping.keys()):
        if not isinstance(key, str):
            continue
        parts = tuple(key.split("."))
        path = prefix + parts
        if len(path) >= len(target) and path[: len(target)] == target:
            index = len(target) - len(prefix) - 1
            respelled = ".".join((*parts[:index], new_leaf, *parts[index + 1 :]))
            _rename_key(mapping, key, respelled, whole=True)
            renamed = True
        elif target[: len(path)] == path:
            renamed |= _respell_segment(mapping[key], target, new_leaf, path)
    return renamed


def _spells(mapping: Any, target: tuple[str, ...], prefix: tuple[str, ...] = ()) -> bool:
    """Whether *mapping* states *target* or a key below it, however the keys are written."""
    if not isinstance(mapping, dict):
        return False
    for key in mapping:
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if len(path) >= len(target) and path[: len(target)] == target:
            return True
        if target[: len(path)] == path and _spells(mapping[key], target, path):
            return True
    return False


def _refuse_both_standin_spellings(document: Any, rel: str) -> None:
    """Refuse a document that states a retired stand-in key beside its successor.

    Renaming the old key onto the new one would silently replace the new
    block's value with the old one's.

    Raises:
        BuildProfileError: Naming both keys and the one to remove.
    """
    from osprey_connectors.types import STANDIN

    for parent in (
        ("virtual_accelerator",),
        ("config", "control_system", "connector"),
        ("config", "services"),
    ):
        old_path = (*parent, _RETIRED_STANDIN_TYPE)
        new_path = (*parent, STANDIN)
        if _spells(document, old_path) and _spells(document, new_path):
            shown = parent[1:] if parent[0] == "config" else parent
            old = ".".join((*shown, _RETIRED_STANDIN_TYPE))
            new = ".".join((*shown, STANDIN))
            raise BuildProfileError(
                f"{rel} states both `{old}` and `{new}`. `{old}` is the retired spelling "
                f"of `{new}`, so the two cannot both be kept: remove `{old}` (move any "
                f"setting it holds that `{new}` lacks into `{new}` first) and run "
                "`osprey init --revalidate` again. Nothing was rewritten."
            )


def _rename_standin_key(document: Any, rel: str) -> bool:
    """Respell the stand-in's retired names as ``standin``, in place.

    ``virtual_accelerator.live_standin`` becomes ``virtual_accelerator.standin``;
    the connector type ``live_standin``, stated as ``connector:`` or as
    ``config.control_system.type``, becomes ``standin``, and so does the key of a
    ``config.control_system.connector.live_standin`` block and of a
    ``config.services.live_standin`` block. The loader refuses every retired
    spelling; values and comments carry over.

    Args:
        document: One profile document, edited in place.
        rel: The document's repo-relative path, for the refusal.

    Returns:
        Whether anything was renamed.

    Raises:
        BuildProfileError: When the document states a retired key beside its
            successor.
    """
    from osprey_connectors.types import STANDIN

    _refuse_both_standin_spellings(document, rel)

    found = list(_locate(document, ("virtual_accelerator", _RETIRED_STANDIN_TYPE)))
    for container, key in found:
        _rename_key(container, key, STANDIN)
    respelled = _respell_segment(
        document, ("config", "control_system", "connector", _RETIRED_STANDIN_TYPE), STANDIN
    )
    respelled |= _respell_segment(document, ("config", "services", _RETIRED_STANDIN_TYPE), STANDIN)
    for target in (("connector",), ("config", "control_system", "type")):
        for container, key in _locate(document, target):
            value = container[key]
            if isinstance(value, str) and value.strip() == _RETIRED_STANDIN_TYPE:
                container[key] = STANDIN
                respelled = True
    return bool(found) or respelled


def _drop_retired_instruction_keys(document: Any) -> list[str]:
    """Delete the retired instruction-selection keys from one profile document, in place.

    ``rules:``, ``claude_md_template:`` and ``exclude.rules`` each go with the
    comment block that explains them; an ``exclude:`` left empty goes too.
    OSPREY places its own instruction texts by what a login enables, so none of
    them selects anything any more.

    Returns:
        The dotted keys deleted, in document order.
    """
    from .build_profile_document import RETIRED_INSTRUCTION_KEYS

    if not isinstance(document, CommentedMap):
        return []
    dropped: list[str] = []
    for key in RETIRED_INSTRUCTION_KEYS:
        if key in document:
            _drop_key_and_its_comment(document, key)
            dropped.append(key)
    exclude = document.get("exclude")
    if isinstance(exclude, CommentedMap) and "rules" in exclude:
        _drop_key_and_its_comment(exclude, "rules")
        dropped.append("exclude.rules")
        if not exclude:
            _drop_key_and_its_comment(document, "exclude")
    return dropped


def _drop_key_and_its_comment(cm: CommentedMap, key: str) -> None:
    """Delete *key* with the comment block directly above it, in place.

    Only the lines after the last blank line above the key are its own: what a
    blank line sets apart (a commented-out tail of the list before it) belongs
    to the predecessor and stays.
    """
    from .build_profile_emit import _append_trailing, _take_trailing

    keys = list(cm.keys())
    index = keys.index(key)
    kept: list[str] | None = None
    if index > 0:
        above = _take_trailing(cm, keys[index - 1])
        lines = (above or "").splitlines(keepends=True)
        blanks = [n for n, line in enumerate(lines) if not line.strip()]
        if blanks:
            kept = lines[: blanks[-1] + 1]
        elif above:
            _append_trailing(cm, keys[index - 1], above)
    _drop_key_and_pre_comment(cm, key)
    if kept is not None:
        successor = _take_trailing(cm, keys[index - 1]) or ""
        if successor[:1] == "\n":
            # The successor's block opens with its own blank line.
            kept = kept[:-1]
        _append_trailing(cm, keys[index - 1], "".join(kept) + successor)


def _drop_helper_selections(document: Any) -> list[str]:
    """Remove every helper file a ``hooks:`` list names, in place.

    A helper ships as the closure of the hooks that import it, so the build
    refuses one named in the list; the previous release's presets named them.
    Each entry's own line comment goes with it.

    Returns:
        The helper names removed, in list order.
    """
    from osprey.agent_runner.build_artifacts.catalog import BuildArtifactCatalog

    hooks = document.get("hooks") if isinstance(document, dict) else None
    if not isinstance(hooks, CommentedSeq):
        return []
    helpers = BuildArtifactCatalog.default().helpers()
    removed: list[str] = []
    for index in reversed(range(len(hooks))):
        entry = hooks[index]
        if isinstance(entry, str) and f"hooks/{entry}" in helpers:
            removed.insert(0, entry)
            del hooks[index]
    return removed


def _rewrite_shipped_shadows(document: Any, artifacts: list[str]) -> list[str]:
    """Turn every bare entry the deployment ships a file for into that file's path, in place.

    Before the by-name rule such a file replaced the library artifact wherever
    the bare name was selected; now it does only where its path is named. The
    entry keeps its position and its line comment.

    Args:
        document: A round-trip profile or app document.
        artifacts: The repo's list-selected artifacts, as the build names them.

    Returns:
        The paths written, in list order.
    """
    from .profile_conventions import SELECTED_CONVENTION_SOURCES, library_entry_shadow

    shipped = set(artifacts)
    written: list[str] = []
    if not isinstance(document, CommentedMap):
        return written
    for field_name in SELECTED_CONVENTION_SOURCES:
        seq = document.get(field_name)
        if not isinstance(seq, CommentedSeq):
            continue
        for index, entry in enumerate(seq):
            path = library_entry_shadow(field_name, entry)
            if path is not None and path in shipped and path not in seq:
                seq[index] = path
                written.append(path)
    return written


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


def _name_convention_artifacts_text(text: str, rel: str, artifacts: list[str]) -> str:
    """:func:`_name_convention_artifacts` on a file's text, changing nothing else in it.

    For a file revalidate does not otherwise re-dump — an app — so its quoting,
    its empty values and its comments come back byte for byte: a bare entry the
    repo ships a file for becomes that path on its own line, and every artifact
    still unnamed is added as a line of its own.
    """
    from .profile_conventions import SELECTED_CONVENTION_SOURCES, convention_selections

    text = _rewrite_shadow_lines(text, rel, artifacts)
    document = _load_text(text, rel)
    if not isinstance(document, CommentedMap):
        return text
    selected = convention_selections(
        {field: document.get(field) or [] for field in SELECTED_CONVENTION_SOURCES}
    )
    field_for = {key: field for field, key in SELECTED_CONVENTION_SOURCES.items()}
    missing: dict[str, list[str]] = {}
    for artifact in artifacts:
        if artifact not in selected:
            missing.setdefault(field_for[artifact.partition("/")[0]], []).append(artifact)
    for field_name, entries in missing.items():
        text = _append_list_lines(text, rel, field_name, entries)
    return text


def _append_list_lines(text: str, rel: str, field_name: str, entries: list[str]) -> str:
    """*text* with *entries* added to its top-level list *field_name*, line by line.

    A block list gains one line per entry under its last item, a one-line flow
    list gains them inside its brackets, an empty key gains a block under it,
    and an absent key is added as a block above ``config:`` and the comment
    that introduces it (at the end of a file with no ``config:``).
    """
    document = _load_text(text, rel)
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    value = document.get(field_name)
    key_line, key_col = document.lc.key(field_name) if field_name in document else (0, 0)
    # Read off the text: ruamel does not mark an empty `[]` as flow style.
    after_key = lines[key_line][key_col:].split(":", 1)[-1].lstrip() if value is not None else ""
    if isinstance(value, CommentedSeq) and after_key.startswith("["):
        line = lines[key_line]
        start = line.find("[", key_col)
        end = line.find("]", start)
        if start < 0 or end < 0:
            raise BuildProfileError(
                f"{rel}: `{field_name}:` is a flow list over several lines; write it one "
                f"entry per line and run `osprey init --revalidate` again"
            )
        inner = line[start + 1 : end].rstrip()
        joined = ", ".join([inner, *entries]) if inner.strip() else ", ".join(entries)
        lines[key_line] = line[: start + 1] + joined + line[end:]
    elif isinstance(value, CommentedSeq) and len(value):
        first_line, first_col = value.lc.item(0)
        prefix = lines[first_line][:first_col]
        last_line = value.lc.item(len(value) - 1)[0]
        lines[last_line + 1 : last_line + 1] = [f"{prefix}{entry}\n" for entry in entries]
    elif field_name in document:
        block = [f"{' ' * (key_col + 2)}- {entry}\n" for entry in entries]
        lines[key_line + 1 : key_line + 1] = block
    else:
        at = len(lines)
        if "config" in document:
            at = document.lc.key("config")[0]
            while at and lines[at - 1].startswith("#"):
                at -= 1
        lines[at:at] = [f"{field_name}:\n", *(f"  - {entry}\n" for entry in entries)]
    return "".join(lines)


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


def _name_convention_artifacts(document: Any, artifacts: list[str]) -> list[str]:
    """Append every artifact in *artifacts* that *document*'s lists do not select, in place.

    Before the by-name rule a profile's own skills, agents, rules, output styles
    and hooks rendered into every render, and one named like a library artifact
    replaced it wherever the bare name was selected; now each renders only where
    its path is named. So a bare entry the deployment ships a file for becomes
    that path, in place, and every artifact still unnamed is appended — which
    keeps the file's render exactly what it was. No kind is left out for any
    file: trimming one is an edit the operator makes afterwards.

    Args:
        document: A round-trip profile or app document.
        artifacts: Every list-selected convention artifact the repo ships, as
            the build names them (``skills/beam-check``, ``hooks/osprey_limits.py``);
            a facility hook is never among them (its declaration wires it).

    Returns:
        The paths written: rewritten bare entries first, then those appended.
    """
    from .profile_conventions import SELECTED_CONVENTION_SOURCES, convention_selections

    if not isinstance(document, CommentedMap):
        return []
    added = _rewrite_shipped_shadows(document, artifacts)
    lists = {
        field: value if isinstance(value, list) else []
        for field in SELECTED_CONVENTION_SOURCES
        for value in (document.get(field),)
    }
    selected = convention_selections(lists)
    field_for = {key: field for field, key in SELECTED_CONVENTION_SOURCES.items()}
    for artifact in artifacts:
        if artifact in selected:
            continue
        field_name = field_for[artifact.partition("/")[0]]
        seq = document.get(field_name)
        if not isinstance(seq, CommentedSeq):
            keys = list(document.keys())
            if field_name in document:
                position = keys.index(field_name)
                document.pop(field_name)
            else:
                position = keys.index("config") if "config" in keys else len(keys)
            pred = _last_slot(document, keys[position - 1]) if position else None
            document.insert(position, field_name, CommentedSeq())
            seq = document[field_name]
            seq.append(artifact)
            if pred is not None:
                # What followed the key before it introduced the next key; it
                # still does, rather than now sitting above this list.
                _place_after(pred, document, field_name, 0, [])
        elif not len(seq):
            # `skills: []` grows into a block list, the way every list with
            # entries is spelled.
            seq.fa.set_block_style()
            seq.append(artifact)
        else:
            column = _item_column(seq, 2)
            pred = _last_slot(seq, len(seq) - 1)
            seq.append(artifact)
            _place_after(pred, seq, len(seq) - 1, column, [])
        added.append(artifact)
    return added


def _retired_rule_entries(documents: Iterable[Any]) -> list[str]:
    """The entries of every retired ``rules:`` list in *documents*, in order.

    Only a list selects anything; a scalar or other value names no rule.
    """
    return [
        entry
        for document in documents
        if isinstance(document, dict)
        for value in (document.get("rules"),)
        if isinstance(value, list)
        for entry in value
        if isinstance(entry, str)
    ]


def _names_artifacts_by_path(documents: Iterable[Any]) -> bool:
    """Whether a list in *documents* (``profile.yml``, its overlays) names an own artifact by path.

    A path entry (``skills/beam-check``) means something only under the by-name
    rule; before it a list spelled bare names alone. So a profile with one is
    under the rule already, and an artifact it leaves unnamed is one it renders
    nowhere. A login file is not asked: one scaffolded by a newer OSPREY into a
    repo from before the rule names the facility description by path too.
    """
    from .profile_conventions import SELECTED_CONVENTION_SOURCES, convention_selections

    return any(
        convention_selections(
            {
                field: value
                for field in SELECTED_CONVENTION_SOURCES
                for value in (document.get(field),)
                if isinstance(value, list)
            }
        )
        for document in documents
        if isinstance(document, dict)
    )


def _listed_artifacts(artifacts: list[str]) -> list[str]:
    """The artifacts of *artifacts* a list may name: every one but a facility hook.

    A facility hook is wired, and so copied, by its ``claude_code.hooks``
    declaration alone; only a file replacing an OSPREY hook is listed.
    """
    from .profile_conventions import replaces_library_artifact

    return [a for a in artifacts if not a.startswith("hooks/") or replaces_library_artifact(a)]


def _host_session_hooks(config: Any) -> dict[str, list[Any]]:
    """The host's facility hook declarations on every event but the guard event.

    Before the by-name rule an app inherited every host declaration. A guard
    still reaches every app (guards are a floor); any other event reaches only
    an app whose own ``config:`` declares it, so the migration writes it there.
    """
    from .profile_conventions import GUARD_EVENT, declared_hooks

    return {
        event: entries
        for event, entries in declared_hooks(config if isinstance(config, dict) else {}).items()
        if event != GUARD_EVENT and entries
    }


def _yaml_flow(entry: Any) -> str:
    """One declaration entry as a single-line YAML value."""
    if isinstance(entry, str):
        return entry
    return yaml.safe_dump(dict(entry), default_flow_style=True, sort_keys=False).strip()


def _carry_host_hooks_text(text: str, rel: str, declared: dict[str, list[Any]]) -> str:
    """*text* (an app file) declaring each of the host's *declared* hooks it does not yet.

    Each missing entry is added under the app's own dotted
    ``claude_code.hooks.<event>`` key — appended to it when the app has one,
    added at the top of ``config:`` otherwise — and nothing else in the file
    changes.

    Raises:
        BuildProfileError: If the app declares that event in another spelling,
            which a line edit cannot extend safely.
    """
    from .profile_conventions import declared_hook_path, declared_hooks

    for event, entries in declared.items():
        document = _load_text(text, rel)
        if not isinstance(document, CommentedMap):
            return text
        config = document.get("config")
        own = declared_hooks(config) if isinstance(config, CommentedMap) else {}
        have = {declared_hook_path(e) for e in own.get(event, [])}
        missing = [e for e in entries if declared_hook_path(e) not in have]
        if not missing:
            continue
        key = f"claude_code.hooks.{event}"
        lines = text.splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        value = config.get(key) if isinstance(config, CommentedMap) else None
        if isinstance(value, CommentedSeq) and len(value) and not value.fa.flow_style():
            first_line, first_col = value.lc.item(0)
            prefix = lines[first_line][:first_col]
            last_line = value.lc.item(len(value) - 1)[0]
            lines[last_line + 1 : last_line + 1] = [f"{prefix}{_yaml_flow(e)}\n" for e in missing]
        elif event in own:
            raise BuildProfileError(
                f"{rel}: declares claude_code.hooks.{event} in a spelling revalidate cannot "
                f"extend; add {', '.join(_yaml_flow(e) for e in missing)} to it by hand, or "
                f"spell it as one `{key}:` block list and run `osprey init --revalidate` again"
            )
        else:
            if isinstance(config, CommentedMap) and len(config):
                at, column = config.lc.key(next(iter(config)))
                indent = " " * column
            elif "config" in document:
                at, indent = document.lc.key("config")[0] + 1, "  "
            else:
                lines.append("config:\n")
                at, indent = len(lines), "  "
            block = [
                f"{indent}# Carried from profile.yml: an app runs a host hook on {event} "
                "only where it declares it.\n",
                f"{indent}{key}:\n",
                *(f"{indent}  - {_yaml_flow(e)}\n" for e in missing),
            ]
            lines[at:at] = block
        text = "".join(lines)
    return text


def _catalog_stem(build_profile: Any) -> str | None:
    """``<s>`` when a catalog ``build_profile`` names ``<d>/<s>.yml`` for a directory ``<d>`` read as tiers."""
    if not isinstance(build_profile, str):
        return None
    dirs = "|".join(re.escape(d) for d in _TIER_DIRS_RETIRED_FIRST)
    match = re.fullmatch(rf"(?:\./)?(?:{dirs})/([^/]+)\.yml", build_profile.strip())
    return match.group(1) if match else None


def _moved_login_text(
    root: Path, text: str, rel: str, target: str, profile_name: str, steps: list[str]
) -> str:
    """The ``tiers/`` file a login file left in ``apps/`` becomes.

    One that was never edited — it hashes to what ``osprey init`` emitted into
    ``apps/`` (:data:`MOVED_APP_LOGINS`), or to what it emits into ``tiers/``
    today, shipped shadows named by path either way — is re-emitted from the
    bundled login it names, which restamps its provenance. An edited one keeps
    its lines and gains ``lists: own`` and, unless it spells it,
    ``control_system.writes: never``; *steps* says how to take the bundled
    login instead.
    """
    from .build_profile_emit import emit_layer_delta_yaml
    from .build_profile_presets import list_tiers

    data = _safe_load(text, rel)
    source = _layer_source(text, data)
    bundled = source.rsplit("/", 1)[-1] if source else None
    if bundled in list_tiers():
        normalized = shipped_shadow_texts(root, {rel: text})[rel]
        emitted = shipped_shadow_texts(
            root,
            {target: emit_layer_delta_yaml(f"{TIERS_DIRNAME}/{bundled}", profile_name, target)},
        )[target]
        hashes = (_content_hash(_safe_load(normalized, rel)), _text_hash(normalized))
        frozen = MOVED_APP_LOGINS.get(bundled)
        current = (_content_hash(_safe_load(emitted, target)), _text_hash(emitted))
        if (frozen is not None and hashes == tuple(frozen)) or hashes == current:
            return emitted

    moved = (
        text
        if isinstance(data, dict) and data.get("lists") == "own"
        else (_put_knobs(text, rel, {"lists": "own"}))
    )
    config = _safe_load(moved, rel).get("config") if isinstance(data, dict) else None
    if not (isinstance(config, dict) and list(_tier_key_values(config))):
        moved = _pin_never(moved, rel)
    note = (
        f"; to take the bundled `{bundled}` login instead, run `osprey scaffold tiers --force`"
        if bundled in list_tiers()
        else ""
    )
    steps.append(
        f"{rel} has been edited, so it moved to {target} as written, with `lists: own` and "
        f"`{_TIER_KEY}: never`{note}"
    )
    return moved


def _pin_never(text: str, rel: str) -> str:
    """*text* with ``control_system.writes: never`` added at the end of its ``config:``."""
    document = _load_text(text, rel)
    if not isinstance(document, CommentedMap):
        return text
    config = document.get("config")
    if not isinstance(config, CommentedMap):
        document["config"] = CommentedMap({_TIER_KEY: "never"})
    else:
        config[_TIER_KEY] = "never"
    return _dump_text(document)


def revalidate_repo(root: Path, *, preset: str | None = None) -> RevalidateResult:
    """Bring the deployment repo at *root* to this OSPREY, in place.

    Every file is read, parsed and rewritten in memory first; the repo is
    touched only once the whole rewrite is planned, so a file that cannot be
    read leaves the repo exactly as it was.

    Args:
        root: The repo root; holds ``profile.yml``.
        preset: The preset to fill from; default: the one the profile records.

    Returns:
        The diff of every changed file, what the fill wrote and left out, and
        the steps left to do by hand.

    Raises:
        BuildProfileError: When the repo cannot be rewritten as it stands (a
            file that is not valid YAML, one key spelled both ways,
            the retired layer directory and ``tiers/`` holding the same file,
            a ``preset`` this OSPREY does not ship, a ``providers.yml`` that
            does not parse, a file at both a retired root or facility path
            and its successor).
    """
    from .build_profile_emit import emit_layer_delta_yaml
    from .profile_conventions import PER_USER_CONTEXT_DIRNAME, convention_source

    root = Path(root)
    before = _snapshot(root)
    result = RevalidateResult()
    steps = result.manual_steps
    writes: dict[str, str] = {}
    deletes: set[str] = set()
    sweeps: list[str] = []

    # ── The profile and its overlays, renamed in memory ─────────────────────
    profile_text = (root / PROFILE_FILENAME).read_text(encoding="utf-8")
    document = _load_text(profile_text, PROFILE_FILENAME)
    if not isinstance(document, CommentedMap):
        raise BuildProfileError(f"{root / PROFILE_FILENAME} is not a mapping")
    catalog = _rewrite_roster_keys(document, PROFILE_FILENAME)
    overlays: dict[str, Any] = {}
    overlay_catalogs: dict[str, dict[str, dict[str, Any]]] = {}
    for variant in known_variants(root):
        overlay_path = variant_profile_path(root, variant)
        rel = overlay_path.relative_to(root).as_posix()
        overlay = _load_text(overlay_path.read_text(encoding="utf-8"), rel)
        if not isinstance(overlay, CommentedMap):
            continue
        overlay_catalogs[rel] = _rewrite_roster_keys(overlay, rel)
        overlays[rel] = overlay
    documents = {PROFILE_FILENAME: document, **overlays}
    # The files the profile extends inside the repo carry its keys too.
    parents = _extends_parents(root, documents)
    # Read before the retired keys go: a `rules/<name>` path entry puts the
    # profile under the by-name rule.
    retired_rules = _retired_rule_entries(
        [*documents.values(), *(parent for _text, parent in parents.values())]
    )
    rules_named_by_path = any(entry.startswith("rules/") for entry in retired_rules)
    for rel, doc in documents.items():
        _drop_helper_selections(doc)
        _drop_retired_instruction_keys(doc)
        _rename_standin_key(doc, rel)
    retired_in_parents: set[str] = set()
    for rel, (text, _parent) in parents.items():
        before.setdefault(rel, text)
        instructions_dropped = _drop_retired_instruction_keys(_parent)
        if _rename_standin_key(_parent, rel) or instructions_dropped:
            retired_in_parents.add(rel)

    # ── Root entries at retired root paths: planned before every other pass ──
    root_plan, facility = _plan_retired(
        root, documents, {rel: parent for rel, (_text, parent) in parents.items()}
    )
    if facility.start_set:
        _put_start_set(document, facility.start_set)
    before.update(_tree_texts(root, root_plan.before_trees()))
    before.update(_tree_texts(root, [root_plan.source(tree) for tree in facility.trees]))

    # ── Which file each catalog entry built ─────────────────────────────────
    _refuse_dir_clash(root)
    _refuse_non_login_files(root)
    steps.extend(root_plan.elsewhere_steps)
    steps.extend(facility.manual_steps)
    on_disk = {
        p.stem
        for d in _TIER_DIRS_RETIRED_FIRST
        if (root / d).is_dir()
        for p in (root / d).glob("*.yml")
    }
    pinned = {
        container[key]
        for doc in documents.values()
        for _label, container, key in _tier_pins(doc.get("config"))
        if isinstance(container[key], str)
    }
    built_from: dict[str, list[str]] = {}
    for name, fields in catalog.items():
        stem = _catalog_stem(fields.get("build_profile"))
        if "build_profile" in fields and stem != name:
            built_from.setdefault(stem or "", []).append(name)
    file_renames: dict[str, str] = {}
    for stem, names in built_from.items():
        name = names[0]
        if len(names) == 1 and stem in on_disk and name not in on_disk and stem not in pinned:
            file_renames[stem] = name
            continue
        for name in names:
            steps.append(
                f"the `{RETIRED_CATALOG_KEY}:` catalog built {name!r} from "
                f"{catalog[name]['build_profile']}, and a tier is now built from "
                f"{TIERS_DIRNAME}/{name}.yml; rename that file to {TIERS_DIRNAME}/{name}.yml "
                f"or pin its users to the file's own name"
            )
    for rel, overlay_catalog in overlay_catalogs.items():
        for name, fields in overlay_catalog.items():
            stem = _catalog_stem(fields.get("build_profile"))
            if "build_profile" in fields and stem != name and file_renames.get(stem or "") != name:
                steps.append(
                    f"{rel} built {name!r} from {fields['build_profile']} in its `{RETIRED_CATALOG_KEY}:` "
                    f"catalog, which is gone; a tier is built from {TIERS_DIRNAME}/{name}.yml"
                )

    # ── Tier files: keep, re-emit, or turn into a shared login ──────────────
    layers: dict[str, _Layer] = {}
    for dirname in _TIER_DIRS_RETIRED_FIRST:
        base = root / dirname
        for path in sorted(base.glob("*.yml")) if base.is_dir() else ():
            stem = file_renames.get(path.stem, path.stem)
            layers[stem] = _Layer(
                f"{dirname}/{path.name}",
                f"{TIERS_DIRNAME}/{stem}.yml",
                path.read_text(encoding="utf-8"),
            )
    # Login files `osprey init` wrote into apps/ before logins moved to tiers/;
    # each is moved below, after the write-posture pass.
    apps_dir = root / APPS_DIRNAME
    existing_apps = {p.stem: p for p in sorted(apps_dir.glob("*.yml"))} if apps_dir.is_dir() else {}

    profile_name = str(document.get("name") or root.name)
    apps: dict[str, tuple[str, str]] = {}
    # The file each shared login is written to, by its name.
    shared_rels: dict[str, str] = {}
    for stem, layer in layers.items():
        data = _safe_load(layer.text, layer.origin)
        source = _layer_source(layer.text, data)
        retired = RETIRED_PRESETS.get(source) if source else None
        if retired is None:
            continue
        rel = layer.rel
        successor = retired.successor
        successor_rel = f"{TIERS_DIRNAME}/{successor}.yml"
        edited = (
            _content_hash(data) != retired.content_hash
            or _text_hash(layer.text) != retired.text_hash
        )
        taken = successor != stem and (successor in layers or successor in existing_apps)
        if retired.kind == _SHARED and not edited and taken:
            steps.append(
                f"{rel} was made from `{source}` and never edited, but {successor_rel} already "
                f"exists, so it stays a tier. To run it as the `{successor}` shared login: list "
                f"`{successor}` under `shared:` and remove {rel} and the users pinned to it"
            )
            continue
        if edited:
            if retired.kind == _SHARED:
                # The one edit worth naming: a model the card ran on, which the
                # bundled login does not set, so it stays in the file.
                model = data.get("model") if isinstance(data, dict) else None
                kept = f", its `model: {model}` among them," if model else ""
                steps.append(
                    f"{rel} was made from `{source}` and has been edited, so it stays a tier "
                    f"with your edits{kept} in it. To run it as the `{successor}` shared "
                    f"login: give {successor_rel} `lists: own` and the bundled "
                    f"`{successor}` login's lists (`osprey scaffold tiers --force` writes "
                    f"them; carry your edits over), list `{successor}` under `shared:`, and "
                    f"remove the users pinned to it"
                )
            else:
                steps.append(
                    f"{rel} was made from `{source}` and has been edited, so it is kept as "
                    f"it is; it has no provenance block, so `osprey validate` cannot report "
                    f"its drift from the bundled `{successor}` tier"
                )
            continue
        if retired.kind == _SHARED:
            if rel != successor_rel:
                deletes.add(rel)
            if successor_rel not in writes:
                writes[successor_rel] = emit_layer_delta_yaml(
                    f"{TIERS_DIRNAME}/{successor}", profile_name, successor_rel
                )
            apps[stem] = (successor, successor)
            shared_rels[successor] = successor_rel
        else:
            emitted = emit_layer_delta_yaml(f"{TIERS_DIRNAME}/{successor}", profile_name, rel)
            if stem != successor:
                # Titled after the file, as the previous release titled it.
                emitted = emitted.replace(
                    f"{profile_name} ({successor})", f"{profile_name} ({stem})"
                )
            writes[rel] = emitted

    # A shared login made by an earlier run that stopped before its users
    # moved: the users still pinned to it move now.
    tiers_left = {
        stem
        for stem, layer in layers.items()
        if layer.rel not in deletes and stem not in shared_rels
    }
    # The model provider is a deployment fact: a tier that spells one is
    # refused at build, and which provider the deployment runs is the
    # operator's call, so the key is named here rather than moved or dropped.
    for stem in sorted(tiers_left):
        layer = layers[stem]
        data = _safe_load(writes.get(layer.rel, layer.text), layer.rel)
        if isinstance(data, dict) and "provider" in data:
            steps.append(
                f"{layer.rel} spells `provider: {data['provider']}`, which a tier may not: "
                f"the provider lives in {PROFILE_FILENAME}; remove it from {layer.rel} and set "
                f"it in {PROFILE_FILENAME} if every login should run on it"
            )
    for stem, layer in layers.items():
        if stem in apps or stem in shared_rels or layer.rel in deletes:
            continue
        if _owns_lists(layer.text, layer.rel):
            source = _layer_source(layer.text, _safe_load(layer.text, layer.rel))
            if source and source not in RETIRED_PRESETS:
                # A shared login a run already moved (``logbook`` or ``tiers/logbook``).
                apps[stem] = (stem, source.rsplit("/", 1)[-1])
                shared_rels[stem] = layer.rel
                tiers_left.discard(stem)
    for stem, path in existing_apps.items():
        if stem in apps or stem in tiers_left:
            continue
        rel = f"{APPS_DIRNAME}/{path.name}"
        text = path.read_text(encoding="utf-8")
        source = _layer_source(text, _safe_load(text, rel))
        if source and source not in RETIRED_PRESETS:
            # Materialized from a bundled login (``logbook`` or ``apps/logbook``).
            apps[stem] = (stem, source.rsplit("/", 1)[-1])
            shared_rels.setdefault(stem, rel)

    # ── The roster ──────────────────────────────────────────────────────────
    config = document.get("config")
    if isinstance(config, dict):
        _rename_apps_groups(config)
    pinned_apps = {
        container[key]
        for _label, container, key in _tier_pins(config)
        if isinstance(container[key], str) and container[key] in apps
    }
    if pinned_apps and isinstance(config, dict):
        roster = _preset_roster()
        removed = _move_users_to_shared(config, apps, roster)
        if removed:
            _ensure_shared_group(config, roster)
        for user in removed:
            slot = f"{convention_source(PER_USER_CONTEXT_DIRNAME)}/{user}"
            with _reading(root, root_plan, [slot]) as reading:
                slot_empty = _context_slot_empty(reading / slot)
                slot_held = (reading / slot).exists()
            if slot_empty:
                sweeps.append(slot)
            elif slot_held:
                steps.append(
                    f"{display_path(PER_USER_CONTEXT_DIRNAME, user)}/ held context for the "
                    f"{user!r} card, which is now a shared login "
                    f"with no per-user context; move what you need and delete the folder"
                )

    for rel, doc in documents.items():
        for label, container, key in _tier_pins(doc.get("config")):
            value = container[key]
            if not isinstance(value, str):
                continue
            if value in apps:
                steps.append(
                    f"{rel}: `{label}` names {value!r}, which is now the shared login "
                    f"`{apps[value][0]}` that everyone on the roster opens; name a tier from "
                    f"{TIERS_DIRNAME}/ instead"
                )
            elif value not in tiers_left:
                steps.append(
                    f"{rel}: `{label}` names {value!r}, which has no file in "
                    f"{TIERS_DIRNAME}/; add {TIERS_DIRNAME}/{value}.yml or name a tier that has one"
                )

    # ── What the dropped catalogs carried ───────────────────────────────────
    knobs: dict[str, dict[str, Any]] = {}
    for rel, cat in {PROFILE_FILENAME: catalog, **overlay_catalogs}.items():
        overlay_knobs: dict[str, dict[str, Any]] = {}
        for name, fields in cat.items():
            for knob, value in fields.items():
                if knob == "build_profile":
                    continue
                if knob in RENDER_KEYS:
                    target = knobs if rel == PROFILE_FILENAME else overlay_knobs
                    target.setdefault(name, {})[knob] = value
                elif knob == "landing_group":
                    if name not in apps:
                        steps.append(
                            f"{rel} put {name!r} under the landing heading {value!r} through "
                            f"its `{RETIRED_CATALOG_KEY}:` catalog, which is gone; group its cards with "
                            f"`{_WT_LABEL}.landing.groups`"
                        )
                else:
                    steps.append(
                        f"{rel} set `{knob}` for {name!r} in its `{RETIRED_CATALOG_KEY}:` catalog, which "
                        f"is gone; the key has no successor and was dropped"
                    )
        for name, values in overlay_knobs.items():
            steps.append(
                f"{rel} set {', '.join(sorted(values))} for {name!r} in its "
                f"`{RETIRED_CATALOG_KEY}:` catalog, which is gone; set them at the top of "
                f"{TIERS_DIRNAME}/{name}.yml if every variant should have them"
            )
    for name, values in knobs.items():
        if name in apps:
            rel = shared_rels.get(apps[name][0], f"{TIERS_DIRNAME}/{apps[name][0]}.yml")
            text = writes.get(rel) or (root / rel).read_text(encoding="utf-8")
        elif name in tiers_left:
            rel = layers[name].rel
            text = writes.get(rel, layers[name].text)
        else:
            steps.append(
                f"the `{RETIRED_CATALOG_KEY}:` catalog set {', '.join(sorted(values))} for {name!r}, "
                f"which has no file in {TIERS_DIRNAME}/; set them at the "
                f"top of that file once it exists"
            )
            continue
        writes[rel] = _put_knobs(text, rel, values)

    # ── The write posture, in every file kept ───────────────────────────────
    # After the tier files are classified (a retired preset is recognized by
    # its text as the previous release wrote it) and before the fill, which
    # must see the tier key where the retired one stood rather than add it.
    for rel, doc in list(documents.items()):
        _drop_governed_policies(doc, rel, result.retired_policies)
        _drop_gallery_write_key(doc, rel, result.retired_keys)
        _drop_bridge_keys(doc, rel, result.retired_keys)
        rewrote = _rewrite_write_keys(doc, rel, steps)
        dumped = _dump_text(doc)
        text = _rewrite_write_prose(dumped, rel, steps, rewrote=rewrote)
        if text != dumped:
            documents[rel] = _load_text(text, rel)
    for rel, (_text, parent) in parents.items():
        unchanged = _dump_text(parent)
        for name, fields in _rewrite_roster_keys(parent, rel).items():
            steps.append(
                f"{rel} set {', '.join(sorted(fields))} for {name!r} in its "
                f"`{RETIRED_CATALOG_KEY}:` catalog, which is gone; set them at the top of "
                f"{TIERS_DIRNAME}/{name}.yml"
            )
        _drop_governed_policies(parent, rel, result.retired_policies)
        _drop_gallery_write_key(parent, rel, result.retired_keys)
        _drop_bridge_keys(parent, rel, result.retired_keys)
        rewrote = _rewrite_write_keys(parent, rel, steps)
        dumped = _dump_text(parent)
        if dumped != unchanged:
            writes[rel] = _rewrite_write_prose(dumped, rel, steps, rewrote=rewrote)
    document = documents[PROFILE_FILENAME]
    kept_layers = {layers[stem].rel: layers[stem].text for stem in sorted(tiers_left)}
    for stem, layer in layers.items():
        if stem in shared_rels and layer.rel == shared_rels[stem]:
            kept_layers.setdefault(layer.rel, layer.text)
    for path in existing_apps.values():
        kept_layers.setdefault(f"{APPS_DIRNAME}/{path.name}", path.read_text(encoding="utf-8"))
    shared_files = set(shared_rels.values())
    # Files left to the operator with a retired write key still in them: the
    # build refuses them, so the preset pass below must not read them.
    left_by_hand: set[str] = set()
    for rel, original in kept_layers.items():
        if rel in deletes:
            continue
        text = writes.get(rel, original)
        try:
            layer_doc = _load_text(text, rel)
        except BuildProfileError:
            # The round-trip reader is stricter than the build's (a key
            # written twice, say), so a file it refuses is not rewritten.
            data = _safe_load(text, rel)
            if isinstance(data, dict) and retired_write_answer(data.get("config")) is not None:
                left_by_hand.add(rel)
                steps.append(
                    f"{rel} spells the retired `{RETIRED_WRITES_LEAF}` keys but could not be "
                    f"rewritten in place; replace them with `{_TIER_KEY}: allowed` or "
                    f"`{_TIER_KEY}: never` by hand"
                )
            continue
        dropped = _drop_governed_policies(layer_doc, rel, result.retired_policies)
        dropped = _drop_gallery_write_key(layer_doc, rel, result.retired_keys) or dropped
        dropped = _drop_bridge_keys(layer_doc, rel, result.retired_keys) or dropped
        dropped = _rename_standin_key(layer_doc, rel) or dropped
        rewrote = _rewrite_write_keys(layer_doc, rel, steps, shared=rel in shared_files)
        moved_type = _move_tier_type(layer_doc, rel, steps)
        rewritten = _rewrite_write_prose(
            _dump_text(layer_doc) if rewrote or dropped or moved_type else text,
            rel,
            steps,
            rewrote=rewrote,
        )
        if rewritten != text:
            writes[rel] = rewritten
    # ── Login files left in apps/: moved to tiers/ ──────────────────────────
    # After the write-posture pass, so the text compared and moved is the one
    # that pass left: a moved file always says `never`.
    moved: dict[str, str] = {}
    for stem, path in existing_apps.items():
        rel = f"{APPS_DIRNAME}/{path.name}"
        moved_rel = f"{TIERS_DIRNAME}/{path.name}"
        if moved_rel in writes or (stem in layers and layers[stem].rel not in deletes):
            steps.append(
                f"{rel} is a login file, but {moved_rel} already exists, so it was not moved; "
                f"merge the two into {moved_rel} by hand and delete {rel}"
            )
            continue
        kept_text = writes.pop(rel, "") or path.read_text(encoding="utf-8")
        writes[moved_rel] = _moved_login_text(root, kept_text, rel, moved_rel, profile_name, steps)
        deletes.add(rel)
        moved[rel] = moved_rel
        if shared_rels.get(stem) == rel:
            shared_rels[stem] = moved_rel

    # ── Own skills, agents, rules, output styles, hooks: named ──────────────
    # Each now renders only where a list names it. profile.yml and every
    # `lists: own` login name all of them, which is what each render carried
    # before; a tier that adds inherits profile.yml's lists. A facility hook is
    # the exception: its declaration wires and copies it, so it is never
    # listed, and each `lists: own` login declares the host's non-guard hooks
    # it used to inherit. A profile whose lists already name an artifact by
    # path is under the rule already: what it leaves unnamed stays unnamed.
    from .profile_conventions import (
        CONVENTION_DIRS,
        unselected_convention_artifacts,
    )

    by_name = rules_named_by_path or _names_artifacts_by_path(documents.values())
    with _reading(root, root_plan, [c.source for c in CONVENTION_DIRS]) as reading:
        shipped = _listed_artifacts(unselected_convention_artifacts(reading, frozenset()))
    session_hooks = _host_session_hooks(document.get("config"))
    if not by_name and (shipped or session_hooks):
        if shipped:
            _name_convention_artifacts(document, shipped)
        own_rels = {
            rel
            for rel in (*_own_list_logins(root), *writes)
            if rel.startswith(f"{TIERS_DIRNAME}/") and rel.endswith(".yml")
        }
        own_rels = {
            rel
            for rel in own_rels
            if _owns_lists(writes.get(rel) or (root / rel).read_text(encoding="utf-8"), rel)
        }
        for rel in sorted(own_rels - deletes):
            text = writes.get(rel) or (root / rel).read_text(encoding="utf-8")
            named = _name_convention_artifacts_text(text, rel, shipped) if shipped else text
            named = _carry_host_hooks_text(named, rel, session_hooks)
            if named != text:
                writes[rel] = named

    # ── App lines: tier `apps:` and retired spellings, carried to the root ──
    # Before the preset pass, which parses every file and refuses both.
    layer_texts = {layer.rel: layer.text for layer in layers.values()}
    tiers_dir = root / TIERS_DIRNAME
    on_disk_tiers = (
        [f"{TIERS_DIRNAME}/{p.name}" for p in sorted(tiers_dir.glob("*.yml"))]
        if tiers_dir.is_dir()
        else []
    )
    tier_rels = {
        rel
        for rel in (*writes, *layer_texts, *on_disk_tiers)
        if PurePosixPath(rel).parent.as_posix() == TIERS_DIRNAME and rel.endswith(".yml")
    }
    tier_rels -= deletes | {layer.origin for layer in layers.values() if layer.origin != layer.rel}

    def _tier_text(rel: str) -> str:
        if rel in writes:
            return writes[rel]
        if rel in layer_texts:
            return layer_texts[rel]
        return (root / rel).read_text(encoding="utf-8")

    parent_docs = {
        rel: _load_text(writes.get(rel, text), rel) for rel, (text, _parent) in parents.items()
    }
    parent_texts = {rel: _dump_text(doc) for rel, doc in parent_docs.items()}
    _carry_app_lines(root, documents, parent_docs, tier_rels, _tier_text, writes, result)
    for rel, doc in parent_docs.items():
        if _dump_text(doc) != parent_texts[rel]:
            writes[rel] = _dump_text(doc)

    # ── What the presets changed, providers.yml, provenance ─────────────────
    resolved = _resolve_preset(document, preset, root / PROFILE_FILENAME)
    result.preset = resolved
    if resolved is None:
        steps.append(_NO_PRESET_STEP)
    elif PRESET_DATA_BUNDLE_KEY in document:
        _drop_key_and_pre_comment(document, PRESET_DATA_BUNDLE_KEY)
    renamed_away = {f"{TIERS_DIRNAME}/{old}.yml" for old in file_renames}
    planned = {**writes, **{rel: _dump_text(doc) for rel, doc in documents.items()}}
    # A tier this run renames or moves is at its new path only once the plan is
    # applied: until then its text is the one read from the old path.
    for layer in layers.values():
        if layer.origin != layer.rel and layer.rel not in deletes:
            planned.setdefault(layer.rel, layer.text)
    plan, covered, app_digests = _apply_presets(
        root,
        document,
        resolved,
        planned,
        deletes | renamed_away | left_by_hand,
        writes,
        result,
    )
    if (root / PROVIDERS_FILENAME).is_file():
        writes[PROVIDERS_FILENAME] = plan.text
        result.providers_kept = plan.carried
    preset_hash = ""
    if resolved is not None:
        preset_hash = compute_preset_hash(resolved) or "(unavailable)"
        # The packaged catalog's hash, not the repo file's: the saved copy
        # written below records the packaged catalog, and that is what a later
        # run compares the stamp with.
        _stamp_provenance(
            document, resolved, preset_hash, compute_providers_hash(packaged_catalog_path())
        )

    # ── The saved copy: what the presets produce today ──────────────────────
    from .build_profile_updates import PRESET_BASE_DIR, saved_copy_texts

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
    deletes |= set(old_base) - set(base_texts)
    writes.update(base_texts)

    # ── Retired instruction-selection keys, in every login file kept ────────
    login_rels = {
        rel
        for rel in writes
        if rel.endswith(".yml") and rel.startswith((f"{TIERS_DIRNAME}/", f"{APPS_DIRNAME}/"))
    }
    tiers_dir = root / TIERS_DIRNAME
    if tiers_dir.is_dir():
        login_rels |= {f"{TIERS_DIRNAME}/{path.name}" for path in tiers_dir.glob("*.yml")}
    for rel in sorted(retired_in_parents - set(writes)):
        writes[rel] = _dump_text(parents[rel][1])
    for rel in sorted(login_rels - deletes - renamed_away):
        if rel not in writes and not (root / rel).is_file():
            continue
        login = _load_text(writes.get(rel) or (root / rel).read_text(encoding="utf-8"), rel)
        if _drop_retired_instruction_keys(login):
            writes[rel] = _dump_text(login)

    _restamp_floor(document)
    for rel, doc in documents.items():
        writes[rel] = _dump_text(doc)
    if resolved is not None:
        writes[PROFILE_FILENAME] = _restamp_header(writes[PROFILE_FILENAME], resolved, preset_hash)

    # ── A render's rule files: the deployment's own move into the profile ───
    _plan_rule_moves(root, root_plan, writes, deletes, steps)

    # ── A person's text in the retired flat layout moves to its own slot ────
    _plan_context_moves(root, root_plan, writes, deletes, steps)

    # ── Apply: nothing above touched the repo ───────────────────────────────
    root_moved = _make_moves(root, root_plan.moves)
    _move_retired_layer_dir(root)
    facility_moved = _apply_facility(root, facility)
    for old, new in file_renames.items():
        old_rel, new_rel = f"{TIERS_DIRNAME}/{old}.yml", f"{TIERS_DIRNAME}/{new}.yml"
        if (root / old_rel).is_file():
            _git_move(root, old_rel, new_rel)
    for rel in sorted(deletes):
        (root / rel).unlink(missing_ok=True)
    for rel, text in writes.items():
        path = root / rel
        if path.is_file() and path.read_text(encoding="utf-8") == text:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    # After profile.yml: until it lists the start set, the scenarios' marks are the only record.
    replace_files(facility.scenarios)
    for rel in sweeps:
        shutil.rmtree(root / rel)
    if resolved is not None:
        from .build_profile_updates import bundled_app_dir, copy_bundled_app

        for name in result.copied_apps:
            copy_bundled_app(
                bundled_app_dir(resolved, name),
                root / APPS_DIRNAME / name,
                resolved,
                compute_preset_hash(resolved),
            )

    renamed = {layer.origin: layer.rel for layer in layers.values() if layer.origin != layer.rel}
    renamed.update(moved)
    _apply_root_edits(root, root_plan, renamed, steps)
    _apply_root_deletes(root, root_plan)
    steps.extend(root_plan.manual_steps)
    renamed.update(_then(root_moved, facility_moved))
    after = {
        **_snapshot(root),
        **_tree_texts(root, facility.trees),
        **_tree_texts(root, root_plan.after_trees()),
    }
    result.diff, result.changed = _diff(before, after, renamed)
    return result


#: The ownership entries no render honours any more: a rule is a piece of the
#: profile's ``agent/rules/``, and ``CLAUDE.md`` is composed from pieces.
_RETIRED_OWNERSHIP_PREFIXES = ("rules/", "claude-md")

#: Where, under the state zone, ``--revalidate`` keeps the text of a ``CLAUDE.md``
#: a render held as the deployment's own, mirroring the render's path: the next
#: regen composes that file from pieces and replaces it.
_CLAUDE_MD_KEPT_DIR = "agent_data/claude-md"


def _render_dirs(root: Path) -> list[Path]:
    """``build/`` and every login render its ``config.yml`` names, each holding a ``config.yml``."""
    from .profile_conventions import BUILD_OUTPUT_DIR

    build = root / BUILD_OUTPUT_DIR
    config_path = build / "config.yml"
    if not config_path.is_file():
        return []
    dirs = [build]
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return dirs
    modules = config.get("modules") if isinstance(config, dict) else None
    terminals = modules.get("web_terminals") if isinstance(modules, dict) else None
    renders = terminals.get("renders") if isinstance(terminals, dict) else None
    for spec in (renders or {}).values() if isinstance(renders, dict) else ():
        project_path = spec.get("project_path") if isinstance(spec, dict) else None
        if not isinstance(project_path, str):
            continue
        render = root / project_path
        if render not in dirs and (render / "config.yml").is_file():
            dirs.append(render)
    return dirs


def _bundled_rule_fact(name: str) -> str | None:
    """The base fact of OSPREY's rule *name*, or ``None`` when OSPREY ships no such rule."""
    from .profile_conventions import bundled_rule
    from .templates.claude_code import bundled_base_fact

    piece = bundled_rule(name)
    return None if piece is None else bundled_base_fact(piece)


def _plan_context_moves(
    root: Path,
    root_plan: Any,
    writes: dict[str, str],
    deletes: set[str],
    steps: list[str],
) -> None:
    """Plan step 12: move each person's flat ``agent/context/<user>.md`` to ``<user>/extra.md``.

    Args:
        root: The repo root.
        root_plan: The root moves, whose sources say where a profile file sits
            before they are applied.
        writes: The planned writes, extended in place.
        deletes: The planned deletes, extended in place.
        steps: The steps left to do by hand, extended in place.
    """
    from .profile_conventions import (
        CONTEXT_BASELINE_FILENAME,
        PER_USER_CONTEXT_DIRNAME,
        PERSON_TEXT_FILENAME,
        convention_source,
    )
    from .profile_root import USERS_DIRNAME

    context = convention_source(PER_USER_CONTEXT_DIRNAME)

    def existing(rel: str) -> Path | None:
        for path in (root / rel, root / root_plan.source(rel)):
            if path.is_file():
                return path
        return None

    directory = next(
        (d for d in (root / context, root / root_plan.source(context)) if d.is_dir()), None
    )
    if directory is None:
        return
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        name = entry.stem
        if (
            not entry.is_file()
            or entry.suffix != ".md"
            or entry.name.startswith(".")
            or entry.name == CONTEXT_BASELINE_FILENAME
        ):
            continue
        person_file = f"{USERS_DIRNAME}/{name}.yml"
        if person_file not in writes and existing(person_file) is None:
            continue
        flat = f"{context}/{entry.name}"
        slot = f"{context}/{name}/{PERSON_TEXT_FILENAME}"
        text = entry.read_text(encoding="utf-8")
        held = existing(slot)
        there = writes.get(slot) or (held.read_text(encoding="utf-8") if held else None)
        if there is None:
            writes[slot] = text
            deletes.add(flat)
        elif there == text:
            deletes.add(flat)
        else:
            steps.append(
                f"{flat} is {name!r}'s text in a layout OSPREY no longer reads, and "
                f"{slot} already holds other text: merge the two into {slot} by hand, "
                f"delete {flat}, then run `osprey init --revalidate` again"
            )


def _plan_rule_moves(
    root: Path,
    root_plan: Any,
    writes: dict[str, str],
    deletes: set[str],
    steps: list[str],
) -> None:
    """Plan step 11: move each render's own rule files into ``agent/rules/``, drop the entries.

    Args:
        root: The repo root.
        root_plan: The root moves, whose sources say where a profile file sits
            before they are applied.
        writes: The planned writes, extended in place.
        deletes: The planned deletes, extended in place.
        steps: The steps left to do by hand, extended in place.
    """
    from osprey.build.manifest import MANIFEST_FILENAME

    from .profile_conventions import convention_source, ownership_name
    from .templates.claude_code import (
        RETIRED_RULES_DIR,
        _manifest_user_owned,
        base_fact,
        owned_rule_files,
        piece_form,
        rule_piece_slot,
    )

    def profile_text(slot: str) -> str | None:
        if slot in writes:
            return writes[slot]
        for path in (root / slot, root / root_plan.source(slot)):
            if path.is_file():
                return path.read_text(encoding="utf-8")
        return None

    for render in _render_dirs(root):
        config_rel = (render / "config.yml").relative_to(root).as_posix()
        config_text = writes.get(config_rel) or (render / "config.yml").read_text(encoding="utf-8")
        config = _load_text(config_text, config_rel)
        scaffold = config.get("scaffold") if isinstance(config, dict) else None
        listed = scaffold.get("user_owned") if isinstance(scaffold, dict) else None
        user_owned = [n for n in listed if isinstance(n, str)] if isinstance(listed, list) else []
        kept: set[str] = set()
        for rel in owned_rule_files(render, user_owned):
            render_rel = (render / rel).relative_to(root).as_posix()
            slot = rule_piece_slot(rel)
            name = PurePosixPath(rel).relative_to(RETIRED_RULES_DIR).as_posix().removesuffix(".md")
            fact = _bundled_rule_fact(name)
            text = piece_form((render / rel).read_text(encoding="utf-8"), fact)
            existing = profile_text(slot)
            if existing is None:
                writes[slot] = text
                deletes.add(render_rel)
            elif (base_fact(existing) == base_fact(text)) if fact else existing == text:
                # A copy of OSPREY's rule states nothing in its frontmatter but
                # ``based_on``; a rule of the deployment's own is the same only
                # when every line of it is.
                deletes.add(render_rel)
            else:
                kept.add(ownership_name(rel, is_directory=False))
                steps.append(
                    f"{render_rel} is the deployment's own and differs from {slot}, which "
                    f"was kept: merge the two into {slot} by hand, delete {render_rel}, then "
                    "run `osprey init --revalidate` again"
                )
        claims = [*user_owned, *_manifest_user_owned(render)]
        if any(n.startswith("claude-md") for n in claims) and (render / "CLAUDE.md").is_file():
            claude_md = (render / "CLAUDE.md").relative_to(root).as_posix()
            kept_copy = f"{STATE_DIR_NAME}/{_CLAUDE_MD_KEPT_DIR}/{claude_md}"
            writes[kept_copy] = (render / "CLAUDE.md").read_text(encoding="utf-8")
            steps.append(
                f"{claude_md} was the deployment's own; OSPREY composes it from pieces now, so "
                f"the next regen replaces it. Its text is kept in {kept_copy}: carry any of "
                f"your own into {display_path('rules')}/<name>.md"
            )
        retired = [
            n for n in user_owned if n.startswith(_RETIRED_OWNERSHIP_PREFIXES) and n not in kept
        ]
        if retired and isinstance(listed, list):
            for entry in list(listed):
                if entry in retired:
                    listed.remove(entry)
            writes[config_rel] = _dump_text(config)
        manifest_path = render / MANIFEST_FILENAME
        if manifest_path.is_file():
            manifest_rel = manifest_path.relative_to(root).as_posix()
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                manifest = None
            recorded = manifest.get("user_owned") if isinstance(manifest, dict) else None
            if isinstance(recorded, dict):
                dropped = [
                    n
                    for n in recorded
                    if n.startswith(_RETIRED_OWNERSHIP_PREFIXES) and n not in kept
                ]
                for n in dropped:
                    del recorded[n]
                if not recorded:
                    manifest.pop("user_owned", None)
                if dropped:
                    writes[manifest_rel] = json.dumps(manifest, indent=2) + "\n"

    # Every other copy of an OSPREY rule the profile holds states what it was taken from.
    rules_source = convention_source("rules")
    for path in (root / rules_source, root / root_plan.source(rules_source)):
        if not path.is_dir():
            continue
        for rule in sorted(path.rglob("*.md")):
            name = rule.relative_to(path).as_posix().removesuffix(".md")
            slot = display_path("rules", f"{name}.md")
            fact = _bundled_rule_fact(name)
            if fact is None or slot in writes:
                continue
            text = rule.read_text(encoding="utf-8")
            head = re.match(r"\A---\n(.*?)^---$", text, re.DOTALL | re.MULTILINE)
            if head and re.search(r"^based_on:", head.group(1), re.MULTILINE):
                continue
            writes[slot] = piece_form(text, fact)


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
    texts: dict[str, str],
    gone: set[str],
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

    covered = covered_files(root, preset=preset, texts=texts, gone=gone)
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
        item.rel: _flat_document(_safe_load(_text_of(root, item.rel, texts), item.rel))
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
            target = _load_text(_text_of(root, item.rel, texts), item.rel)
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
            # The one-time fill is the old fill, which read profile.yml alone.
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
            writes[item.rel] = _restamp_tier(_text_of(root, item.rel, {**texts, **writes}), item)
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


def _text_of(root: Path, rel: str, texts: dict[str, str]) -> str:
    return texts[rel] if rel in texts else (root / rel).read_text(encoding="utf-8")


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
        text = _text_of(root, PROVIDERS_FILENAME, {})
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
# App lines: tier-file `apps:` and the retired root spellings, carried to the
# deployment's one line per application
#
# Before, each render resolved an application by merging the root entry under
# its own tier entry (string lists unioned) and taking the tier's `lists:`
# default for an absent `shown`. The step computes that result per render from
# the raw YAML, then writes the root line that reproduces it under the member
# grammar: the selection is kept, not the spelling.
# ─────────────────────────────────────────────────────────────────────────────

_APP_LINE_KEYS = ("shown", "panel_hidden", "access")


@dataclass(frozen=True)
class _AppRender:
    """One render an app line selects: the host, a person tier, a shared login."""

    member: str
    """The member that selects exactly this render: ``host``, ``tier:<t>``, a card name."""
    person: bool
    """A person tier, which ``roster`` covers."""
    add: bool
    """Whether an absent ``shown`` shows the app here (the ``lists:`` default)."""


def _union_merge(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """The merge every layer went through before: child wins, string lists union."""
    merged = dict(base)
    for key, value in child.items():
        below = merged.get(key)
        if isinstance(below, dict) and isinstance(value, dict):
            merged[key] = _union_merge(below, value)
        elif (
            isinstance(below, list)
            and isinstance(value, list)
            and all(isinstance(x, str) for x in [*below, *value])
        ):
            merged[key] = list(dict.fromkeys([*below, *value]))
        elif isinstance(below, list) and isinstance(value, list):
            merged[key] = [*below, *value]
        else:
            merged[key] = value
    return merged


def _raw_apps(document: Any) -> dict[str, dict[str, Any]]:
    apps = _plain(document.get("apps")) if isinstance(document, dict) else None
    if not isinstance(apps, dict):
        return {}
    return {str(n): (e if isinstance(e, dict) else {}) for n, e in apps.items()}


def _is_new_spelling(entry: dict[str, Any]) -> bool:
    """Whether *entry* already spells a member-keyed line (nothing to carry)."""
    return (
        isinstance(entry.get("shown"), list)
        or isinstance(entry.get("panel_hidden"), dict)
        or isinstance(entry.get("access"), dict)
    )


def _old_render_result(
    root_entry: dict[str, Any], tier_entry: dict[str, Any] | None, add: bool
) -> tuple[bool, bool, Any]:
    """``(shown, panel_hidden, access)`` one render carried before the migration."""
    entry = _union_merge(root_entry, tier_entry or {})
    shown = entry.get("shown")
    if not isinstance(shown, bool):
        shown = add
    if not shown:
        return (False, False, None)
    return (True, entry.get("panel_hidden") is True, entry.get("access"))


def _app_line(renders: list[_AppRender], results: dict[str, tuple[bool, bool, Any]]) -> dict:
    """The shortest member-keyed line that gives every render its *results*.

    Each render is selected by exactly one emitted key, so the line never relies
    on precedence; a key is emitted only for a render the line shows.
    """
    persons = [r for r in renders if r.person]
    shown = [r for r in renders if results[r.member][0]]
    shown_persons = [r for r in shown if r.person]
    line: dict[str, Any] = {}
    if any(results[r.member][0] != r.add for r in renders):
        members = ["host"] if any(r.member == "host" for r in shown) else []
        if persons and len(shown_persons) == len(persons):
            members.append("roster")
        else:
            members.extend(r.member for r in shown_persons)
        members.extend(r.member for r in shown if not r.person and r.member != "host")
        line["shown"] = members
    for key, index, default in (("panel_hidden", 1, False), ("access", 2, None)):
        mapping: dict[str, Any] = {}
        host = [r for r in shown if r.member == "host"]
        for r in host:
            if results[r.member][index] != default:
                mapping[r.member] = results[r.member][index]
        values = [results[r.member][index] for r in shown_persons]
        if values and all(v == values[0] for v in values) and values[0] != default:
            mapping["roster"] = values[0]
        else:
            for r in shown_persons:
                if results[r.member][index] != default:
                    mapping[r.member] = results[r.member][index]
        for r in shown:
            if not r.person and r.member != "host" and results[r.member][index] != default:
                mapping[r.member] = results[r.member][index]
        if mapping:
            line[key] = mapping
    return line


def _replace_merge(below: dict[str, Any], line: dict[str, Any]) -> dict[str, Any]:
    """Two app lines merged as layers merge them now: ``shown`` replaces, keys merge."""
    merged: dict[str, Any] = {}
    shown = line.get("shown", below.get("shown"))
    if shown is not None:
        merged["shown"] = shown
    for key in ("panel_hidden", "access"):
        mapping = {**below.get(key, {}), **line.get(key, {})}
        if mapping:
            merged[key] = mapping
    return merged


def _same_line(a: dict[str, Any], b: dict[str, Any]) -> bool:
    def norm(line: dict[str, Any]) -> dict[str, Any]:
        out = dict(line)
        if "shown" in out:
            out["shown"] = sorted(out["shown"])
        return out

    return norm(a) == norm(b)


def _yaml_value(value: Any) -> Any:
    if isinstance(value, dict):
        mapping = CommentedMap()
        for key, item in value.items():
            mapping[key] = _yaml_value(item)
        return mapping
    if isinstance(value, list):
        seq = CommentedSeq(value)
        seq.fa.set_flow_style()
        return seq
    return value


def _set_line_value(container: Any, key: str, value: Any) -> None:
    """Set ``container[key]``, keeping what trailed the old node or the last one."""
    value = _yaml_value(value)
    if key in container:
        text, column = _get_tail(_last_slot(container, key))
        old = container.ca.items.pop(key, None)
        container[key] = value
        if text:
            _set_tail(_last_slot(container, key), text, column)
        # The comment lines above the key (slot 1) belong to it, not to its value.
        if old and len(old) > 1 and old[1]:
            container.ca.items.setdefault(key, [None, None, None, None])[1] = old[1]
        return
    keys = list(container.keys())
    if not keys:
        container[key] = value
        return
    pred = _last_slot(container, keys[-1])
    column = _key_column(container, keys[0], 0)
    container[key] = value
    _place_after(pred, container, key, column, [])


def _drop_key(container: Any, key: str) -> None:
    _drop_node(container, key, _predecessor(container, key), _key_column(container, key, 0))


def _describe_line(line: dict[str, Any]) -> str:
    if not line:
        return "no line (every render takes its `lists:` default)"
    return "; ".join(
        f"{key}: {json.dumps(line[key], separators=(', ', ': '))}"
        for key in _APP_LINE_KEYS
        if key in line
    )


def _extends_chain(root: Path, rel: str, documents: dict[str, Any]) -> list[str]:
    """*rel* and its local ``extends:`` bases, deepest base first."""
    chain = [rel]
    seen = {rel}
    anchor = root.resolve()
    while True:
        base = documents[chain[0]].get("extends") if chain[0] in documents else None
        if not isinstance(base, str):
            break
        path = (anchor / PurePosixPath(chain[0]).parent / base).resolve()
        if not path.is_relative_to(anchor):
            break
        parent = path.relative_to(anchor).as_posix()
        if parent not in documents or parent in seen:
            break
        chain.insert(0, parent)
        seen.add(parent)
    return chain


def _carry_app_lines(
    root: Path,
    documents: dict[str, Any],
    parents: dict[str, Any],
    tier_rels: Iterable[str],
    text_of: Any,
    writes: dict[str, str],
    result: RevalidateResult,
) -> None:
    """Rewrite tier ``apps:`` and retired root app spellings into root app lines.

    Reads ``profile.yml``, each variant overlay (*documents*), each local
    ``extends:`` base (*parents*, round-trip documents changed in place) and each
    tier file (*tier_rels*, read through *text_of*); computes every render's
    selection the way the loader did before the migration, and writes in each
    document the complete line reproducing it over the layers beneath. Each
    carried line is reported in ``result.applied``; anything that cannot be
    written is left in place and reported in ``result.manual_steps``.
    Idempotent: a repo with no tier ``apps:`` and no retired spelling is left as is.
    """
    from .build_profile_document import retired_app_line_spellings
    from .build_profile_emit import effective_web_terminals
    from .build_profile_merge import shared_login_names

    steps = result.manual_steps
    tiers: dict[str, tuple[str, Any]] = {}
    unwritable: set[str] = set()
    for rel in sorted(set(tier_rels)):
        text = text_of(rel)
        try:
            tier_doc = _load_text(text, rel)
        except BuildProfileError:
            # The round-trip reader is stricter than the build's (a key written
            # twice, say): read it plainly, and leave its `apps:` to the operator.
            tier_doc = _safe_load(text, rel)
            tier_doc = tier_doc if isinstance(tier_doc, dict) else {}
            unwritable.add(rel)
        tiers[PurePosixPath(rel).stem] = (rel, tier_doc)
    tier_apps = {stem: _raw_apps(doc) for stem, (_rel, doc) in tiers.items()}
    all_docs = {**documents, **parents}
    retired = any(retired_app_line_spellings(_plain(doc)) for doc in all_docs.values())
    if not retired and not any("apps" in doc for _rel, doc in tiers.values()):
        return

    profile_chain = _extends_chain(root, PROFILE_FILENAME, all_docs)
    chains = {rel: _extends_chain(root, rel, all_docs) for rel in parents}
    chains[PROFILE_FILENAME] = profile_chain
    for rel in documents:
        if rel != PROFILE_FILENAME:
            chains[rel] = [*profile_chain, rel]
    # Bases first, then profile.yml, then each overlay over it.
    order = [rel for rel in profile_chain if rel != PROFILE_FILENAME]
    order += [rel for rel in parents if rel not in order]
    order += [PROFILE_FILENAME, *sorted(rel for rel in documents if rel != PROFILE_FILENAME)]

    # Read before any document is rewritten: every result is the old one.
    raw = {rel: _plain(doc) for rel, doc in all_docs.items()}

    def merged_root(chain: list[str]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for rel in chain:
            merged = _union_merge(merged, raw[rel] if isinstance(raw[rel], dict) else {})
        return merged

    # Apps already spelled the new way anywhere are not this step's to touch.
    untouchable = {
        name
        for doc in [*all_docs.values(), *(d for _r, d in tiers.values())]
        for name, entry in _raw_apps(doc).items()
        if _is_new_spelling(entry)
    }
    carried = {
        name
        for doc in all_docs.values()
        for name, entry in _raw_apps(doc).items()
        if any(isinstance(entry.get(k), bool) for k in ("shown", "panel_hidden"))
        or isinstance(entry.get("access"), list | str)
    } | {name for apps in tier_apps.values() for name in apps}
    for name in sorted(untouchable & carried):
        steps.append(
            f"apps.{name} mixes the member-keyed line with retired spellings or tier "
            f"`apps:` entries, so it was not carried; write its one line in "
            f"{PROFILE_FILENAME} by hand"
        )

    effective: dict[str, dict[str, dict[str, Any]]] = {}

    def below_of(rel: str, name: str) -> dict[str, Any]:
        chain = chains[rel]
        for lower in reversed(chain[:-1]):
            if name in effective.get(lower, {}):
                return effective[lower][name]
        return {}

    for rel in order:
        doc = all_docs[rel]
        merged = merged_root(chains[rel])
        root_apps = apps if isinstance(apps := merged.get("apps"), dict) else {}
        config = merged.get("config")
        web = effective_web_terminals(config if isinstance(config, dict) else {})
        shared = shared_login_names(merged) if web.get("enabled") else frozenset()
        renders = [_AppRender("host", False, True)]
        for stem, (_trel, tdoc) in sorted(tiers.items()):
            add = (tdoc.get("lists") or "add") == "add"
            if stem in shared:
                renders.append(_AppRender(stem, False, add))
            else:
                renders.append(_AppRender(f"tier:{stem}", True, add))
        own = _raw_apps(doc)
        effective[rel] = {}
        for name in sorted(root_apps):
            if name in untouchable:
                continue
            root_entry = root_apps[name] if isinstance(root_apps[name], dict) else {}
            results = {"host": _old_render_result(root_entry, None, True)}
            for render, stem in zip(renders[1:], sorted(tiers), strict=True):
                results[render.member] = _old_render_result(
                    root_entry, tier_apps[stem].get(name), render.add
                )
            target = _app_line(renders, results)
            below = below_of(rel, name)
            entry = own.get(name)
            spelled = entry is not None and any(k in entry for k in _APP_LINE_KEYS)
            if _same_line(target, below) and not spelled:
                effective[rel][name] = below
                continue
            written = {} if _same_line(target, below) else target
            if not isinstance(doc.get("apps"), CommentedMap):
                _set_line_value(doc, "apps", {})
            apps_map = doc["apps"]
            if not isinstance(apps_map.get(name), CommentedMap):
                _set_line_value(apps_map, name, {})
            for key in _APP_LINE_KEYS:
                if key in written:
                    _set_line_value(apps_map[name], key, written[key])
                elif key in apps_map[name]:
                    _drop_key(apps_map[name], key)
            got = _replace_merge(below, written)
            effective[rel][name] = got
            if _same_line(got, target):
                result.applied.append(f"{rel}: apps.{name} carried as {_describe_line(written)}")
            else:
                steps.append(
                    f"{rel}: apps.{name} could not be carried in this file alone: the layers "
                    f"beneath it give {_describe_line(below)}, which its line cannot take back; "
                    f"what every render saw before is {_describe_line(target)}"
                )

    for stem, (rel, tdoc) in sorted(tiers.items()):
        if "apps" not in tdoc:
            continue
        if untouchable & set(tier_apps[stem]):
            continue
        if rel in unwritable:
            steps.append(
                f"{rel}: its `apps:` lines are carried in {PROFILE_FILENAME}, but the file "
                "could not be rewritten in place; delete its `apps:` block by hand"
            )
            continue
        for name, entry in tier_apps[stem].items():
            extra = sorted(set(entry) - set(_APP_LINE_KEYS))
            if name not in merged_root(profile_chain).get("apps", {}) or extra:
                steps.append(
                    f"{rel}: apps.{name} names "
                    + (
                        f"{', '.join(extra)}, which only profile.yml sets"
                        if extra
                        else "an application profile.yml does not list"
                    )
                    + "; it was dropped with the tier's `apps:`, so set it in "
                    f"{PROFILE_FILENAME} by hand if it is still wanted"
                )
        _drop_key(tdoc, "apps")
        writes[rel] = _dump_text(tdoc)
        result.applied.append(
            f"{rel}: `apps:` removed; its lines are carried in {PROFILE_FILENAME}"
        )
