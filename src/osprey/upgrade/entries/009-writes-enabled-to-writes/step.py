"""Rewrite the retired write-posture keys of every profile document to ``control_system.writes``.

A document's answer is ``allowed`` when any of its retired leaves is a literal
``true`` and ``never`` otherwise; a login that ``shared:`` names in any build is
always ``never``. One leaf becomes the new key, the others are deleted, and
every other byte is kept. A comment stanza a release shipped is replaced by its
successor and a commented example of a retired key is deleted, unless it stands
under a comment that is no shipped one, with nothing but other examples and
bare ``#`` lines between.

A document the rewrite cannot decide is left as it is: one whose new key gives
another answer, one where a mapping would be left empty, one that is not valid
YAML, one in another repository, and a login that comes to ``allowed`` and may be
shared, because a file that can say so is missing, linked or unreadable.
``writes-enabled-to-writes-by-hand`` lists what is left.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, OverflowError, LookupError, AttributeError)

_SECTION = "control_system"
_CONNECTOR = (_SECTION, "connector")
_OLD = "writes_enabled"
_NEW = "writes"
_NEW_KEY = "control_system.writes"
_NEVER = "never"
_ALLOWED = "allowed"
_SHARED = ("modules", "web_terminals", "shared")
#: What each preset says of the shared logins to a profile that extends it.
_DEMO = {
    "config": {"modules.web_terminals": {"shared": ["logbook", "knowledge", "channel-finder"]}}
}
_PRESETS: dict[str, dict[str, Any]] = {
    "demo": _DEMO,
    "control-assistant": _DEMO,
    "hello-world": {},
}
_LAYER_DIRS = ("tiers", "profiles")
_YAML_SUFFIXES = (".yml", ".yaml")

#: The overlay ``.env.variant`` selects.
_SELECTED = re.compile(
    r"""^[ \t]*(?:export[ \t]+)?OSPREY_PROFILE_VARIANT[ \t]*=[ \t]*["']?([\w.-]+)""", re.MULTILINE
)

#: A commented example of a retired key, in any spelling.
_EXAMPLE = re.compile(r"^\s*#\s*(?:[^\s#:]+\.)?writes_enabled\s*:")

#: A commented-out key line, as the words after its ``#``.
_COMMENTED_KEY = re.compile(r"[\w\-]*[._][\w.\-]*:(\s|$)")


class _Stanza(NamedTuple):
    """The ``height`` comment lines a release shipped right above ``anchor``, and their successor.

    ``digest`` is the SHA-256 of those lines without their indentation, so a
    stanza somebody edited never matches. ``anchor`` is the line below, after
    the keys are rewritten; the successor takes its indentation.
    """

    anchor: str
    height: int
    digest: str
    successor: tuple[str, ...] = ()


_STANZAS = (
    _Stanza(
        "control_system.writes: allowed",
        7,
        "ac361105ab01d4cd2a662d5f42d71ee2fa27841d59519084cb1313f05c12e940",
        (
            "# Write ceiling, the FIRST guard in the write-safety chain: `never` refuses",
            "# every hardware write before the limits check or the approval prompt is",
            "# consulted, `asked` lets a login's write switch reach the position that",
            "# prompts, and `allowed` also the position that does not. This preset ships",
            "# `asked`; the read-only tier pins `never`, the admin tier `allowed`. Each",
            "# login's own switch for each machine decides, so a ceiling arms nothing.",
        ),
    ),
    _Stanza(
        "# Where the simulator runs: `served` is its container over Channel Access; `in_process` is inside this process, with no container.",
        4,
        "af5020608bfe8231dea1508462dd9880cbb16c3e7cc680e01c565692e127d15a",
    ),
    _Stanza(
        "# Channel the target switch reads to prove the live machine is reachable.",
        3,
        "ce6a8cf56ab8a75fd66cda2b9d67d9a9e465bae5e3d03f25c8aba1ca6e265e75",
    ),
    _Stanza(
        "# Seconds an ENS lookup, a property read or a property set is given.",
        1,
        "eacda895bd3b9b217dea11b3de9c5bdaf04bdba82a45e527c43ced885e4329e2",
        ("# long a call is given and the probe channel every connector type answers.",),
    ),
    _Stanza(
        "# Property the target switch reads to prove this machine is reachable.",
        3,
        "268822f74f972ad272b373bc687b5419e76c3c45be3fd9d141daa8562253af2f",
    ),
    _Stanza(
        "# control_system.connector.tango.probe_channel: sys/tg_test/1/ampli",
        2,
        "09c939480a710bcd937052fb6ca9076e2b1f1ba29bbb7f5a92e64cd4fe68ae90",  # osprey:not-a-port — digest digits
        ("# Device attribute the target switch reads to prove this machine is reachable.",),
    ),
    _Stanza(
        "- limits            # Enforce per-channel min/max limits before writes",
        1,
        "e80aca8e8c01cb79c19c83637e2958d48b8e86843a5b865a4ea618be86d3806e",
        (
            "- writes-check      # Kill switch: refuse every write while its machine's write switch is off",
        ),
    ),
    _Stanza(
        "# Delete the line on a laptop: the simulator image is amd64-only, so a",
        3,
        "7557ddf3c86a9245e4d5b1dc31a72d46a89e8c2fd425b42702f6c42170e11afe",
        (
            "# meets there is a real machine's behaviour — the write switch, approval",
            '# prompts, limit refusals — under the "Rehearsal — nothing moves" banner,',
            "# on something that cannot move a magnet.",
        ),
    ),
    _Stanza(
        "# control_system.target_display_names.standin: Rehearsal",
        2,
        "7fbcc759924ac0e790c9b07421fd57505d4df780eca762851a2fafd3d947d2fe",
        (
            '# control-target chip. Defaults: "Live", "Rehearsal", "Virtual".',
            "# control_system.target_display_names.live: Live",
        ),
    ),
    _Stanza(
        "# control_system.connector.virtual_accelerator.response_delay_ms: 10",
        3,
        "63e625b48122aeda1e3fa534eee492062bdf6d6d36d2c156b6ec72d0aa71a89d",
        (
            "# Where the virtual accelerator runs: `container` runs it in its own container, over Channel Access; `in_process` runs it inside this process, with no container.",
            "# control_system.connector.virtual_accelerator.serving: container",
            "# Milliseconds each read and write takes when the virtual accelerator runs in process; unread in its container.",
        ),
    ),
    _Stanza(
        "# Limits are optional. `enabled: false` = no limits at all. `mode:",
        1,
        "2c7bb7dd44c3bb487f02d2d985d228835cc477d98fb294422c7574e1d11908cc",
        ("# control_system.target_display_names.va: Virtual",),
    ),
    _Stanza(
        "# The SECOND guard: every write is checked against the records in",
        1,
        "2c7bb7dd44c3bb487f02d2d985d228835cc477d98fb294422c7574e1d11908cc",
        ("# control_system.target_display_names.va: Virtual",),
    ),
    _Stanza(
        "# write is refused before the limits check or the approval prompt is even",
        1,
        "cae435052c5791048c3acd5a74b7d278beac811cf47826bd2bd16e17c49823e9",
        ("# The FIRST guard in the write-safety chain: while `never`, every hardware",),
    ),
    _Stanza(
        "control_system.writes: never",
        1,
        "88194b282cd242f33511a448710834fec5058da5c5925ba1d331d998f33bcfcb",
        ("# consulted. Set it `asked`, rebuild, and the two hooks below take over.",),
    ),
    _Stanza(
        "# at every write surface: channel-write tools land in the rendered",
        4,
        "2651efc04017af2746b818e064ecf4b10f6748a79877c69bea8d5421162c60ba",
        (
            "# This tier pins writes off for every machine the session can be pointed at:",
            "# `control_system.writes: never` is one word for the whole render, and no",
            "# login's write switch can turn a machine on under it. The refusal is enforced",
        ),
    ),
    _Stanza(
        "control_system.writes: never",
        6,
        "6e8ec4d3d2c95777f8c7e9233505b1d3b700599c74998cbe972141ed9e484ed7",
        (
            "# The axis this tier hard-pins. `never` wins over the deployment's own",
            "# ceiling, since a tier's key beats the root's, so no session of this",
            "# tier writes to any machine the deployment configures.",
        ),
    ),
    _Stanza(
        "web.ui_mode: simple",
        7,
        "5607897a863657e458e63b0c944ef857ccf59ec05baadf2828a6722ea2f9bade",
    ),
    _Stanza(
        "#",
        6,
        "b27562646623c3588a64e7185477ae24ef4b3cad9757733725209f53f60bcf86",
        (
            "# `control_system.writes` is this tier's write ceiling, one of `never`, `asked`",
            "# and `allowed`; it ships at `asked`, so each write prompts. A session may write",
            "# to every machine the deployment configures; whether the next write goes",
            "# through is each login's own write switch, so the build arms nothing by itself.",
        ),
    ),
    _Stanza(
        "control_system.writes: allowed",
        6,
        "f570e2a1d6767f477cb13bf517f0012496dc1fc8604a710519ac91bddca0f2dc",
        (
            "# The tier boundary, pinned rather than left to the deployment's root, so",
            "# a root that says `never` does not take this tier's writes away.",
        ),
    ),
    _Stanza(
        "web.ui_mode: expert",
        3,
        "186325d335e1f00d44104d4cd0da7d7e928117eea5c8257369259cabbf0b8096",
    ),
    _Stanza(
        "# What makes this the admin tier is the deployment-editing block below, not a",
        5,
        "10020b2115f76dd4b0400534961374c024fcc9795a1c579f4dea2635433abf30",
        (
            "# The top of `never`, `asked` and `allowed`, one above readwrite's `asked`;",
            "# each machine's write is still decided by the login's own switch.",
        ),
    ),
    _Stanza(
        "#",
        3,
        "7c4114f59e4681876a8e717a2b4473341cb08217693ec7e6b6a874383d5cea71",
        (
            "# build pins writes never and adds the writes-check hook itself. The write pin",
            "# below says the same thing on purpose, so the file reads as what it renders.",
        ),
    ),
    _Stanza(
        "control_system.writes: never",
        2,
        "95d2f2142ddaed64959e9ae2e542ce94bc197b53e6b7e8471578f356d70582fd",
        ("# The write boundary: `never`, the only value a shared login may spell.",),
    ),
)


class _Leaf(NamedTuple):
    """One retired leaf: the mapping holding it, its pair there, the ``config:`` pair it is under."""

    holder: yaml.MappingNode
    key: yaml.ScalarNode
    value: yaml.Node
    top: yaml.ScalarNode
    flat: bool


class _Undecided(Exception):
    """The document is left for a person."""


def plan(root: Path) -> dict[str, bytes | None]:
    root = Path(os.path.normpath(root))
    shared, reasons = _shared_logins(root)
    changes: dict[str, bytes | None] = {}
    for path in _profile_files(root):
        if not _writable(path, root):
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(root)
        login = rel.stem if rel.parts[0] == "tiers" else None
        known = login is None or login in shared or not reasons
        rewritten = _rewrite(text, login in shared if known else None)
        if rewritten != text:
            changes[rel.as_posix()] = rewritten.encode("utf-8")
    return changes


# ── Which files ──────────────────────────────────────────────────────────────


def _profile_files(root: Path) -> list[Path]:
    """``profile.yml``, every layer and variant file, and their ``extends`` bases inside *root*."""
    pending = [root / "profile.yml"]
    for name in _LAYER_DIRS:
        directory = root / name
        if directory.is_dir():
            pending.extend(
                child
                for child in sorted(directory.iterdir())
                if child.suffix in _YAML_SUFFIXES and not child.name.startswith(".")
            )
    return _with_bases(pending, root)


def _with_bases(pending: list[Path], root: Path) -> list[Path]:
    """*pending* and every file inside *root* they reach through ``extends``, each once."""
    found: list[Path] = []
    pending = list(pending)
    while pending:
        path = pending.pop(0)
        if path in found or not path.is_relative_to(root) or not path.is_file():
            continue
        found.append(path)
        document = _load(path)
        bases = document.get("extends") if isinstance(document, dict) else None
        for base in bases if isinstance(bases, list) else [bases]:
            if isinstance(base, str):
                pending.extend(Path(os.path.normpath(at / base)) for at in _anchors(path, root))
    return found


def _anchors(path: Path, root: Path) -> list[Path]:
    """The directories an ``extends`` of *path* is looked up from.

    A build lays a variant over ``profile.yml`` before it follows ``extends``, so
    a variant names its base from the root.
    """
    return [path.parent, root] if path.parent == root / "profiles" else [path.parent]


def _load(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_bytes().decode("utf-8"))
    except (OSError, *_UNREADABLE):
        return None


def _writable(path: Path, root: Path) -> bool:
    """Whether *path* is a plain file of this repository, reached through no link."""
    step = root
    for part in path.relative_to(root).parts:
        step = step / part
        if step.is_symlink() or (step / ".git").exists():
            return False
    return True


# ── Which logins are shared ──────────────────────────────────────────────────


class _NotKnown(Exception):
    """Why a build's list of shared logins cannot be told, naming the file at fault."""


def _shared_logins(root: Path) -> tuple[set[str], list[str]]:
    """The logins a build shares, and each reason a build may share more.

    The builds are ``profile.yml`` alone and with each ``profiles/*.yml`` laid over
    it, each over the bases it extends. A login the files above the one at fault
    name is shared, whatever that one says.
    """
    root = Path(os.path.realpath(root))
    shared: set[str] = set()
    reasons: dict[str, None] = {}
    for overlay in (None, *_overlays(root)):
        layers: list[dict[str, Any]] = []
        try:
            _read_build(root, overlay, layers)
        except _NotKnown as why:
            reasons[str(why)] = None
        whole: dict[str, Any] = {}
        for layer in reversed(layers):
            whole = _without_excluded(_union(whole, layer))
        shared |= _named(whole)
    return shared, [*reasons]


def _overlays(root: Path) -> list[Path]:
    """The overlays a build may select, or the folder itself when it is a link to nothing.

    The one ``.env.variant`` selects counts also when it is missing; with no overlay
    at all, a build ignores the selection.
    """
    folder = root / "profiles"
    if not folder.is_dir():
        return [folder] if folder.is_symlink() else []
    found = [
        path
        for path in sorted(folder.iterdir())
        if path.suffix == ".yml"
        and not path.name.startswith(".")
        and (path.is_file() or path.is_symlink())
    ]
    selected = _selected_overlay(root)
    if found and selected is not None and selected not in found:
        found.append(selected)
    return found


def _selected_overlay(root: Path) -> Path | None:
    """The overlay this host's ``.env.variant`` selects, whether or not it is there."""
    try:
        text = (root / ".env.variant").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    named = _SELECTED.findall(text)
    return root / "profiles" / f"{named[-1]}.yml" if named else None


def _read_build(root: Path, overlay: Path | None, layers: list[dict[str, Any]]) -> None:
    """Add to *layers* the profile with *overlay* laid over it, then each base, nearest first."""
    path = root / "profile.yml"
    above = [path]
    layers.append(_layer(root, path))
    if overlay is not None:
        layers[0] = _union(layers[0], _layer(root, overlay))
    while (base := layers[-1].get("extends")) is not None:
        preset = _PRESETS.get(base.replace("_", "-"))
        if preset is not None:
            layers.append(preset)
            return
        path = path.parent / base
        layers.append(_layer(root, path))
        path = Path(os.path.normpath(path))
        if path in above:
            raise _NotKnown(f"`{_name(root, path)}` extends itself")
        above.append(path)


def _layer(root: Path, path: Path) -> dict[str, Any]:
    """What the document at *path* says of its base and of the shared logins."""
    name = _name(root, path)
    try:
        if os.path.realpath(path) != os.path.normpath(path):
            raise _NotKnown(f"`{name}` is behind a link")
        if not path.exists():
            raise _NotKnown(f"`{name}` is missing")
        document = yaml.safe_load(path.read_bytes().decode("utf-8"))
    except (OSError, RecursionError, *_UNREADABLE):
        document = ()
    if document is None:
        return {}
    if not isinstance(document, dict):
        raise _NotKnown(f"`{name}` cannot be read")
    if not isinstance(document.get("extends"), str | None):
        raise _NotKnown(f"`{name}` states `extends` in a form that cannot be read")
    layer = {"extends": document["extends"]} if "extends" in document else {}
    excluded = document.get("exclude")
    for key in ("config", ".".join(_SHARED)):
        excluded = excluded.get(key) if isinstance(excluded, dict) else None
    if isinstance(excluded, list):
        layer["exclude"] = excluded
    if "config" in document:
        try:
            layer["config"] = _leading_to(document["config"], _SHARED)
        except ValueError:
            raise _NotKnown(
                f"`{name}` states `{'.'.join(_SHARED)}` in a form that cannot be read"
            ) from None
    return layer


def _name(root: Path, path: Path) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def _leading_to(value: Any, target: tuple[str, ...]) -> Any:
    """The part of *value* on the way to the list at the path *target*, each key as spelled.

    Raises :class:`ValueError` when something else stands there.
    """
    if value is None:
        return None
    if not target:
        if not isinstance(value, list) or not all(map(_login, value)):
            raise ValueError("not a list of logins")
        return value
    if not isinstance(value, dict):
        raise ValueError("not a mapping")
    kept: dict[str, Any] = {}
    for key, inner in value.items():
        path = tuple(key.split(".")) if isinstance(key, str) else ()
        if path and target[: len(path)] == path:
            kept[key] = _leading_to(inner, target[len(path) :])
    return kept


def _login(item: Any) -> str | None:
    """The login an item of the list names, or ``None`` when it names none."""
    name = item.get("name") if isinstance(item, dict) else item
    return name if isinstance(name, str) and name else None


def _union(below: dict[str, Any], above: dict[str, Any]) -> dict[str, Any]:
    """The build's merge: mappings join, lists add up, else *above* wins."""
    merged = dict(below)
    for key, value in above.items():
        known = merged.get(key)
        if isinstance(known, dict) and isinstance(value, dict):
            value = _union(known, value)
        elif isinstance(known, list) and isinstance(value, list):
            value = [*known, *value]
        merged[key] = value
    return merged


def _without_excluded(layer: dict[str, Any]) -> dict[str, Any]:
    """*layer* less the shared logins it excludes, by the dotted key alone."""
    key = ".".join(_SHARED)
    config, excluded = layer.get("config"), layer.get("exclude", ())
    held = {name: value for name, value in layer.items() if name != "exclude"}
    if isinstance(config, dict) and isinstance(config.get(key), list):
        items = [item for item in config[key] if item not in excluded]
        held["config"] = {**config, key: items}
    return held


def _named(layer: dict[str, Any]) -> set[str]:
    """The logins every list of *layer* names, in any spelling of its key."""
    lists = _values_at(layer.get("config"), _SHARED)
    return {name for items in lists for name in map(_login, items or ()) if name}


def _values_at(mapping: Any, target: tuple[str, ...]) -> Iterator[Any]:
    """Every value *mapping* gives the dotted path *target*, however it is nested."""
    if not isinstance(mapping, dict):
        return
    for key, value in mapping.items():
        path = tuple(key.split(".")) if isinstance(key, str) else ()
        if path == target:
            yield value
        elif path and target[: len(path)] == path:
            yield from _values_at(value, target[len(path) :])


# ── One document ─────────────────────────────────────────────────────────────


def _rewrite(text: str, shared: bool | None) -> str:
    """*text* with its keys and shipped comments rewritten, or *text* when it is left.

    *shared* is ``None`` for a login that may be shared.
    """
    try:
        before = yaml.safe_load(text)
    except _UNREADABLE:
        return text
    try:
        tree = yaml.compose(text, Loader=yaml.SafeLoader)
        rewritten = _rewrite_keys(text, tree, before, shared)
        after = yaml.safe_load(rewritten)
        commented = _rewrite_comments(rewritten)
        while (again := _rewrite_comments(commented)) != commented:
            commented = again
        return commented if yaml.safe_load(commented) == after else rewritten
    except (_Undecided, yaml.YAMLError, ValueError, OverflowError, RecursionError):
        # The last: a block that holds itself has no end to compare.
        return text


def _rewrite_keys(text: str, tree: yaml.Node | None, before: Any, shared: bool | None) -> str:
    config = _pair_value(tree, "config")
    data = before.get("config") if isinstance(before, dict) else None
    if not isinstance(config, yaml.MappingNode) or not isinstance(data, dict):
        return text
    section = _expanded(data).get(_SECTION)
    answers = _retired_answers(section)
    leaves: list[_Leaf] = []
    blocks: list[tuple[yaml.ScalarNode, yaml.MappingNode]] = []
    written: list[yaml.Node] = []
    _scan(config, (), None, leaves, blocks, written)
    # The nodes hold a key a duplicate shadows, the loaded data one a merge key brings.
    current = [getattr(node, "value", None) for node in written] + [*_stated_ceilings(data)]
    if not leaves:
        if answers:
            raise _Undecided  # reached through an alias or a merge key
        return text
    answer = _ALLOWED if any(value is True for value in answers) and not shared else _NEVER
    if shared is None and answer == _ALLOWED:
        raise _Undecided
    if current:
        if any(value != answer for value in current):
            raise _Undecided
        kept = None
    else:
        kept = _kept_leaf(leaves, blocks)
    dropped = [leaf for leaf in leaves if leaf is not kept]
    if _empties(dropped, blocks if kept is None and not current else []):
        raise _Undecided

    edits = _Edits(text)
    for leaf in dropped:
        edits.delete(leaf, {id(other.key) for other in dropped})
    if kept is not None:
        edits.rename(kept, answer)
    elif not current and blocks:
        edits.insert_first(*blocks[0], f"{_NEW}: {answer}")
    elif not current:
        edits.insert_above(config, leaves[0].top, f"{_NEW_KEY}: {answer}")
    rewritten = edits.apply()
    after = yaml.safe_load(rewritten)
    if {**after, "config": data} != before or not _only_the_posture_changed(
        data, after["config"], answer
    ):
        raise _Undecided
    return rewritten


def _pair_value(node: yaml.Node | None, name: str) -> yaml.Node | None:
    found = None
    for key, value in node.value if isinstance(node, yaml.MappingNode) else []:
        if isinstance(key, yaml.ScalarNode) and key.value == name:
            found = value
    return found


def _scan(
    mapping: yaml.MappingNode,
    prefix: tuple[str, ...],
    top: yaml.ScalarNode | None,
    leaves: list[_Leaf],
    blocks: list[tuple[yaml.ScalarNode, yaml.MappingNode]],
    current: list[yaml.Node],
) -> None:
    """Record every write-posture key under *mapping*, whose path from ``config:`` is *prefix*.

    A key is split on its dots, except a direct child of the connector table,
    which is one connector type whole (``mypkg.Mod``).
    """
    for key, value in mapping.value:
        if not isinstance(key, yaml.ScalarNode):
            continue
        path = prefix + ((key.value,) if prefix == _CONNECTOR else tuple(key.value.split(".")))
        under = top or key
        nested = isinstance(value, yaml.MappingNode)
        if path == (_SECTION,) and nested:
            if top is None:
                blocks.append((key, value))
            _scan(value, path, under, leaves, blocks, current)
        elif path == (_SECTION, _OLD):
            leaves.append(_Leaf(mapping, key, value, under, True))
        elif path == (_SECTION, _NEW):
            current.append(value)
        elif path[:2] == _CONNECTOR and len(path) == 4 and path[3] == _OLD:
            leaves.append(_Leaf(mapping, key, value, under, False))
        elif path[:2] == _CONNECTOR and len(path) < 4 and nested:
            _scan(value, path, under, leaves, blocks, current)


def _kept_leaf(
    leaves: list[_Leaf], blocks: list[tuple[yaml.ScalarNode, yaml.MappingNode]]
) -> _Leaf | None:
    """The leaf the new key takes the place of, or ``None`` when it needs a line of its own.

    The last flat leaf inside a nested ``control_system:`` block when there is
    one, else the last flat leaf, else a first dotted per-type leaf.
    """
    flat = [leaf for leaf in leaves if leaf.flat]
    if blocks:
        inside = [leaf for leaf in flat if leaf.top.value == _SECTION]
        return inside[-1] if inside else None
    if flat:
        return flat[-1]
    return leaves[0] if leaves[0].key is leaves[0].top else None


def _empties(dropped: list[_Leaf], filled: list[tuple[yaml.ScalarNode, yaml.MappingNode]]) -> bool:
    """Whether deleting *dropped* leaves a mapping with nothing in it."""
    given = {id(node) for _key, node in filled[:1]}
    counts: dict[int, int] = {}
    for leaf in dropped:
        counts[id(leaf.holder)] = counts.get(id(leaf.holder), 0) + 1
    return any(
        counts[id(leaf.holder)] == len(leaf.holder.value) and id(leaf.holder) not in given
        for leaf in dropped
    )


def _expanded(mapping: dict, prefix: tuple[str, ...] = ()) -> dict[str, Any]:
    """The nested tree *mapping* addresses, dotted keys folded in, the last spelling winning."""
    tree: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        parts = (key,) if prefix == _CONNECTOR else tuple(key.split("."))
        node = tree
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        leaf = parts[-1]
        if isinstance(value, dict):
            inner = _expanded(value, prefix + parts)
            known = node.get(leaf)
            node[leaf] = {**known, **inner} if isinstance(known, dict) else inner
        else:
            node[leaf] = value
    return tree


def _stated_ceilings(mapping: dict, prefix: tuple[str, ...] = ()) -> Iterator[Any]:
    """Every value the loaded *mapping* gives the new key, a merged (``<<``) one included."""
    for key, value in mapping.items():
        path = (*prefix, *key.split(".")) if isinstance(key, str) else ()
        if path == (_SECTION, _NEW):
            yield value
        elif path == (_SECTION,) and isinstance(value, dict):
            yield from _stated_ceilings(value, path)


def _retired_answers(section: Any) -> list[Any]:
    """The value of every retired leaf of an expanded ``control_system``, each as read."""
    if not isinstance(section, dict):
        return []
    connector = section.get("connector")
    blocks = connector.values() if isinstance(connector, dict) else ()
    return [
        block[_OLD] for block in (section, *blocks) if isinstance(block, dict) and _OLD in block
    ]


def _only_the_posture_changed(before: dict, after: Any, answer: str) -> bool:
    """Whether *after* is *before* without its retired leaves and with the new key at *answer*."""
    if not isinstance(after, dict):
        return False
    wanted, got = _expanded(before), _expanded(after)
    section = wanted.get(_SECTION)
    if not isinstance(section, dict):
        return False
    section.pop(_OLD, None)
    connector = section.get("connector")
    if isinstance(connector, dict):
        holding = [n for n, block in connector.items() if isinstance(block, dict) and _OLD in block]
        for name in holding:
            del connector[name][_OLD]
            if not connector[name]:
                del connector[name]
        if holding and not connector:
            del section["connector"]
    section[_NEW] = answer
    return wanted == got


# ── Text edits by position ───────────────────────────────────────────────────


class _Edits:
    """Replacements of spans of one text, found by the marks of its composed nodes."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._spans: list[tuple[int, int, str]] = []
        self._eol = "\r\n" if "\r\n" in text else "\n"

    def apply(self) -> str:
        text, limit = self._text, len(self._text)
        for start, end, new in sorted(set(self._spans), reverse=True):
            if end > limit:
                raise _Undecided
            text, limit = text[:start] + new + text[end:], start
        return text

    def rename(self, leaf: _Leaf, answer: str) -> None:
        start, end = leaf.key.start_mark.index, leaf.key.end_mark.index
        spelled = self._text[start:end]
        if leaf.flat:
            head, found, tail = spelled.rpartition(_OLD)
            if not found:
                raise _Undecided
            self._spans.append((start, end, head + _NEW + tail))
        else:
            self._spans.append((start, end, _NEW_KEY))
        self._one_line(leaf.value)
        start, end = leaf.value.start_mark.index, leaf.value.end_mark.index
        # A key with no value is marked right after its colon.
        self._spans.append((start, end, answer if start < end else f" {answer}"))

    def delete(self, leaf: _Leaf, going: set[int]) -> None:
        """Delete one leaf: its line and the comment above it, or its part of the braces.

        *going* is the identity of every key being deleted.
        """
        key, value = leaf.key, leaf.value
        self._one_line(value)
        if leaf.holder.flow_style:
            self._delete_in_flow(leaf, going)
            return
        start = self._line_start(key.start_mark.index)
        indent = self._text[start : key.start_mark.index]
        if indent.strip():
            raise _Undecided
        end = self._text.find("\n", max(value.end_mark.index, key.end_mark.index))
        self._spans.append(
            (self._above_comment(start, indent), len(self._text) if end < 0 else end + 1, "")
        )

    def insert_first(self, key: yaml.ScalarNode, block: yaml.MappingNode, entry: str) -> None:
        """Put *entry* first in *block*, which *key* opens."""
        if block.flow_style:
            at = self._text.index("{", block.start_mark.index) + 1
            self._spans.append((at, at, f"{entry}, " if block.value else entry))
            return
        first = block.value[0][0].start_mark.index
        indent = self._text[self._line_start(first) : first]
        at = self._text.find("\n", key.end_mark.index) + 1
        if indent.strip() or not 0 < at <= first:
            raise _Undecided
        self._spans.append((at, at, indent + entry + self._eol))

    def insert_above(self, holder: yaml.MappingNode, key: yaml.ScalarNode, entry: str) -> None:
        """Put *entry* above *key* and the comment that belongs to it."""
        at = key.start_mark.index
        if holder.flow_style:
            self._spans.append((at, at, f"{entry}, "))
            return
        start = self._line_start(at)
        indent = self._text[start:at]
        if indent.strip():
            raise _Undecided
        at = self._above_comment(start, indent)
        self._spans.append((at, at, indent + entry + self._eol))

    def _delete_in_flow(self, leaf: _Leaf, going: set[int]) -> None:
        pairs = leaf.holder.value
        index = next(i for i, (key, _value) in enumerate(pairs) if key is leaf.key)
        start, end = leaf.key.start_mark.index, leaf.value.end_mark.index
        if any(id(key) not in going for key, _value in pairs[index:]):
            end = pairs[index + 1][0].start_mark.index
        elif index:
            # Nothing is kept after this pair, so the comma before it goes too.
            start = pairs[index - 1][1].end_mark.index
        self._spans.append((start, end, ""))

    def _one_line(self, value: yaml.Node) -> None:
        if (
            not isinstance(value, yaml.ScalarNode)
            or value.start_mark.line != value.end_mark.line
            or self._text[value.start_mark.index : value.start_mark.index + 1] in ("&", "!", "*")
        ):
            raise _Undecided

    def _line_start(self, index: int) -> int:
        return self._text.rfind("\n", 0, index) + 1

    def _above_comment(self, start: int, indent: str) -> int:
        """Where the comment lines at *indent* right above the line at *start* begin."""
        while start:
            above = self._line_start(start - 1)
            if not self._text[above:start].startswith(f"{indent}#"):
                break
            start = above
        return start


# ── Comments ─────────────────────────────────────────────────────────────────


def _rewrite_comments(text: str) -> str:
    """*text* with every unedited shipped stanza replaced and the commented examples deleted.

    The examples below prose no replaced stanza accounts for stay, with the bare
    ``#`` lines between them, so the comment written for them is not left behind
    without its subject.
    """
    lines = text.splitlines(keepends=True)
    eol = "\r\n" if "\r\n" in text else "\n"
    replaced: list[tuple[int, int, list[str]]] = []
    for stanza in _STANZAS:
        for index in range(stanza.height, len(lines)):
            start = index - stanza.height
            if (
                lines[index].strip() != stanza.anchor
                or _digest(lines[start:index]) != stanza.digest
                or any(a < index and start < b for a, b, _new in replaced)
            ):
                continue
            pad = lines[index][: len(lines[index]) - len(lines[index].lstrip(" "))]
            replaced.append((start, index, [pad + line + eol for line in stanza.successor]))
    # Each line with whether a replaced stanza accounts for it.
    marked = [(line, False) for line in lines]
    for start, end, new in sorted(replaced, reverse=True):
        marked[start : end + 1] = [(line, True) for line in [*new, lines[end]]]
    kept: list[str] = []
    explained = False  # whether prose of somebody's own stands above, for the examples below it
    for line, ours in marked:
        if _EXAMPLE.match(line):
            if not explained:
                continue
        elif line.strip() != "#":
            explained = not ours and _is_prose(line)
        kept.append(line)
    return "".join(kept)


def _is_prose(line: str) -> bool:
    """Whether *line* is a comment with words in it, neither a ``#`` spacer nor a commented key."""
    stripped = line.strip()
    words = stripped.lstrip("#").strip()
    return stripped.startswith("#") and bool(words) and not _COMMENTED_KEY.match(words)


def _digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(line.strip() for line in lines).encode("utf-8")).hexdigest()
