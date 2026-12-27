"""Raw profile-YAML document reads — the single parse point.

Every layer of the profile pipeline reads its YAML through
:func:`_read_profile_document`: the bundled preset, each host-variant overlay,
the ``extends:`` parent inside :func:`~osprey.cli.build_profile_merge._resolve_extends`,
the positional profile file, and the hashing path. One read point is what lets
the empty-collection flattening and the unsafe-spelling refusals below apply
to every layer identically, so an emptied selection list means the same thing
in the merge as in the parser, and an unsafe spelling is refused whichever
layer carries it.

Kept below the parser: importing it never loads
:mod:`osprey.cli.build_profile_load`, so :mod:`osprey.cli.build_profile_presets`
can use it without gaining a dependency on the parser.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from osprey_connectors import yaml_loader
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import (
    TIER_WORDS,
)

# Top-level collection keys whose value is a plain selection — a list of names,
# or the panel-layout mapping — and whose empty spelling therefore has exactly
# one reading: "none of these". YAML parses a key written with nothing under it
# (every entry commented out, or a delta stub whose list was cleared) to
# ``None``, which is neither the collection the field's type promises nor the
# value the author wrote, so it is flattened to the empty collection here.
#
# Confined to these fields on purpose. The block-shaped keys (``config:``,
# ``lifecycle:``, ``env:``, the connector blocks) are read by parsers that
# already narrow their own empty spelling, and an empty block there is a
# question about inheritance rather than a selection — so they keep the reading
# their own parser gives them.
_EMPTY_COLLECTION_KEYS: dict[str, type] = {
    "hooks": list,
    "skills": list,
    "agents": list,
    "output_styles": list,
    "web_panels": list,
    "dependencies": list,
    "panel_presets": dict,
}


def _normalize_empty_collections(raw: dict[str, Any]) -> dict[str, Any]:
    """Rewrite present-but-empty selection keys to the empty collection, in place.

    Run on every document as it is parsed, and so *before* the ``extends`` and
    tier-delta merges. That placement is the point: it makes an empty
    ``web_panels:`` mean precisely what ``web_panels: []`` means, in the merge
    as well as in the parser. Normalizing only at parse time would leave
    ``None`` to win the merge key-by-key, and a tier delta whose list the
    author had emptied would silently *subtract* the root profile's whole
    selection — a power no list spelling has (that is what ``exclude:`` is
    for).

    A value of the wrong shape is left exactly as written: the schema
    validation downstream names it far better than a silent rewrite would.

    Args:
        raw: One raw profile mapping, mutated in place.

    Returns:
        ``raw``.
    """
    for key, empty in _EMPTY_COLLECTION_KEYS.items():
        if key in raw and raw[key] is None:
            raw[key] = empty()
    return raw


#: Per-render keys a login file may spell and a root profile never does:
#: what the card running that render mounts, seeds from, and runs as. Read
#: from the file by the render projection
#: (:func:`~osprey.deployment.web_terminals.render_naming.render_projection`);
#: no profile field holds them, so a resolved render document does not carry
#: them either.
RENDER_KEYS = frozenset({"extra_mounts", "seed_base", "image"})


class RetiredSpellingError(BuildProfileError):
    """A retired spelling, carrying the fix for each place it can be written.

    A file is told the edit to make; a ``--set`` pair is told the pair to pass
    instead (:meth:`on_the_command_line`).

    Attributes:
        source: How the document is named.
        problem: What is wrong, as a clause.
        hand_fix: The edit that settles it, as a clause.
        command_line: The pair to pass instead, as a clause, or ``None`` when
            the hand edit says it.
    """

    def __init__(
        self,
        source: str,
        problem: str,
        *,
        hand_fix: str,
        command_line: str | None = None,
    ) -> None:
        self.source = source
        self.problem = problem
        self.hand_fix = hand_fix
        self.command_line = command_line
        super().__init__(f"{source}: {problem}; {hand_fix}.")

    def on_the_command_line(self) -> RetiredSpellingError:
        """The same refusal for a ``--set`` pair: the pair to pass instead."""
        return RetiredSpellingError(
            self.source, self.problem, hand_fix=self.command_line or self.hand_fix
        )


def _set_pair(key: str, value: Any) -> str:
    """The ``--set`` pair that spells *key* (a dotted path under ``config``)."""
    return f"pass `--set config.{key}={value}` instead"


# ── Retired write-posture spellings ──────────────────────────────────────────
#
# A login tier's write ceiling is one key, ``control_system.writes: never |
# asked | allowed``. The flat ``control_system.writes_enabled`` and every
# ``control_system.connector.<type>.writes_enabled`` are refused here, at the
# single parse point: a login that spells ``false`` in one would otherwise
# inherit the root's ceiling.

#: The control-system section under ``config:``.
_CONTROL_SYSTEM = "control_system"

#: The connector table inside it, as path segments from ``config``. Each direct
#: child of this mapping is ONE connector type, dots and all
#: (``mypkg.Mod``), exactly as :func:`_retired_tier` reads it.
_CONNECTOR_PATH = (_CONTROL_SYSTEM, "connector")

#: The tier key and the retired posture leaf it replaces.
WRITES_KEY_LEAF = "writes"
RETIRED_WRITES_LEAF = "writes_enabled"

_WRITES_LABEL = f"{_CONTROL_SYSTEM}.{WRITES_KEY_LEAF}"
_FLAT_RETIRED_LABEL = f"{_CONTROL_SYSTEM}.{RETIRED_WRITES_LEAF}"

_NEVER, _ASKED, _ALLOWED = TIER_WORDS

#: The tier key's words that arm anything; an app may spell neither.
_ARMING_WORDS = (_ASKED, _ALLOWED)


@dataclass
class _WriteSpellings:
    """How one ``config:`` mapping spells the write-posture keys.

    Attributes:
        flat: How many times it spells the flat retired leaf.
        per_type: The connector type of every retired leaf spelled per type.
        new: Whether it spells the tier key.
    """

    flat: int = 0
    per_type: list[str] = field(default_factory=list)
    new: bool = False


def _scan_writes(mapping: dict, prefix: tuple[str, ...], found: _WriteSpellings) -> None:
    """Record every write-posture key under *mapping*, whose path from ``config`` is *prefix*.

    Every spelling a config block accepts is matched by splitting keys on dots,
    except a direct child of the connector table, which is one connector type
    whole. A dotted key that runs through the connector table is split all the
    way, as the render splits it, so ``control_system.connector.a.b.writes_enabled``
    is no type's leaf.
    """
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        parts = (key,) if prefix == _CONNECTOR_PATH else tuple(key.split("."))
        path = prefix + parts
        if path[0] != _CONTROL_SYSTEM:
            continue
        if path == (_CONTROL_SYSTEM,):
            if isinstance(value, dict):
                _scan_writes(value, path, found)
        elif path == (_CONTROL_SYSTEM, RETIRED_WRITES_LEAF):
            found.flat += 1
        elif path == (_CONTROL_SYSTEM, WRITES_KEY_LEAF):
            found.new = True
        elif path[:2] == _CONNECTOR_PATH and len(path) == 4 and path[3] == RETIRED_WRITES_LEAF:
            found.per_type.append(path[2])
        elif path[:2] == _CONNECTOR_PATH and len(path) < 4 and isinstance(value, dict):
            _scan_writes(value, path, found)


def _expand_config(mapping: dict, prefix: tuple[str, ...] = ()) -> dict[str, Any]:
    """The nested tree a ``config:`` mapping addresses, dotted keys folded in.

    A leaf spelled more than once holds the value written last in key order,
    and a mapping merges into what earlier keys addressed. A direct child of the
    connector table stays one key (a dotted connector type is one block).
    """
    tree: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        parts = (key,) if prefix == _CONNECTOR_PATH else tuple(key.split("."))
        node = tree
        for part in parts[:-1]:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        leaf = parts[-1]
        if isinstance(value, dict):
            existing = node.get(leaf)
            expanded = _expand_config(value, prefix + parts)
            node[leaf] = {**existing, **expanded} if isinstance(existing, dict) else expanded
        else:
            node[leaf] = value
    return tree


def _retired_leaves(config: dict) -> dict[str, Any]:
    """The retired posture leaves *config* addresses, as a ``control_system`` fragment.

    ``{"writes_enabled": v, "connector": {<type>: {"writes_enabled": v}}}``,
    holding only the leaves present, each with the value the render would
    read. Empty when the document spells none.
    """
    section = _expand_config(config).get(_CONTROL_SYSTEM)
    if not isinstance(section, dict):
        return {}
    leaves: dict[str, Any] = {}
    if RETIRED_WRITES_LEAF in section:
        leaves[RETIRED_WRITES_LEAF] = section[RETIRED_WRITES_LEAF]
    connector = section.get("connector")
    if isinstance(connector, dict):
        per_type = {
            name: {RETIRED_WRITES_LEAF: block[RETIRED_WRITES_LEAF]}
            for name, block in connector.items()
            if isinstance(block, dict) and RETIRED_WRITES_LEAF in block
        }
        if per_type:
            leaves["connector"] = per_type
    return leaves


def _retired_tier(section: Any) -> str:
    """The tier the retired leaves amount to: ``allowed`` or ``never``.

    ``allowed`` when the flat leaf or any connector block's leaf is a literal
    ``True``. Target-blind, as the tier is: one armed machine allows writes for
    every machine. The tier key itself is not consulted.
    """
    if not isinstance(section, dict):
        return _NEVER
    if section.get(RETIRED_WRITES_LEAF) is True:
        return _ALLOWED
    connector = section.get("connector")
    if isinstance(connector, dict) and any(
        isinstance(block, dict) and block.get(RETIRED_WRITES_LEAF) is True
        for block in connector.values()
    ):
        return _ALLOWED
    return _NEVER


def retired_write_answer(config_mapping: Any) -> str | None:
    """The tier a document's retired write-posture leaves amount to.

    ``"allowed"`` when any retired leaf — the flat
    ``control_system.writes_enabled`` or any connector type's
    ``writes_enabled`` — is a literal ``True``, else ``"never"``
    (:func:`_retired_tier`). ``None`` when the mapping spells no
    retired leaf. Every spelling is read (dotted, nested, mixed); a connector
    type is one key, never split on its dots. Pure: *config_mapping* is not
    changed, and the tier key itself is not consulted.

    Args:
        config_mapping: A document's ``config:`` mapping.

    Returns:
        ``"allowed"``, ``"never"`` or ``None``.
    """
    if not isinstance(config_mapping, dict):
        return None
    leaves = _retired_leaves(config_mapping)
    if not leaves:
        return None
    return _retired_tier(leaves)


def _retired_write_label(found: _WriteSpellings) -> str:
    """The first retired write leaf *found* records, as a dotted path."""
    if found.flat:
        return _FLAT_RETIRED_LABEL
    return f"{_CONTROL_SYSTEM}.connector.{found.per_type[0]}.{RETIRED_WRITES_LEAF}"


def _write_spellings_conflict(
    config: dict, found: _WriteSpellings, source: str
) -> RetiredSpellingError | None:
    """The refusal of a retired write leaf beside a ``control_system.writes`` it contradicts.

    ``None`` when the document spells no tier key, or every tier key it spells
    is the tier the retired leaves amount to (:func:`retired_write_answer`):
    then the retired leaves are only a second spelling, to be deleted.
    """
    if not found.new:
        return None
    answer = retired_write_answer(config)
    values = list(_tier_key_values(config))
    if all(value == answer for value in values):
        return None
    shown = ", ".join(repr(value) for value in values)
    old = _retired_write_label(found)
    return RetiredSpellingError(
        source,
        f"`{old}` and `{_WRITES_LABEL}` spell one key twice and disagree (the retired leaves "
        f"amount to {answer!r}, `{_WRITES_LABEL}` is {shown})",
        hand_fix=f"delete `{old}` and keep `{_WRITES_LABEL}` set to the value you mean",
    )


def _tier_key_values(mapping: dict, prefix: tuple[str, ...] = ()) -> Iterator[Any]:
    """Every value *mapping* (a ``config:`` block, path *prefix*) gives ``control_system.writes``.

    Every spelling — dotted, nested, mixed — is visited, not only the one the
    render would keep, so a value a later key shadows is still checked.
    """
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if path[0] != _CONTROL_SYSTEM:
            continue
        if path == (_CONTROL_SYSTEM, WRITES_KEY_LEAF):
            yield value
        elif path == (_CONTROL_SYSTEM,) and isinstance(value, dict):
            yield from _tier_key_values(value, path)


def validate_tier_key_value(raw: dict[str, Any], source: str) -> None:
    """Refuse a ``control_system.writes`` that is not ``never``, ``asked`` or ``allowed``.

    Runs after :func:`refuse_retired_write_keys` on every document it
    sees — files, text and the ``--set`` layer. Only the exact lowercase strings pass: a boolean, ``null``,
    ``"Allowed"`` or ``"yes"`` is refused rather than read as a tier. Whether
    a login may spell an arming word is its audience's question, judged where
    the render is composed.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On any other value.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    values = list(_tier_key_values(config))
    if not values:
        return
    for value in values:
        if not (isinstance(value, str) and value in TIER_WORDS):
            raise BuildProfileError(
                f"{source}: `{_WRITES_LABEL}` must be `{_NEVER}`, `{_ASKED}` or `{_ALLOWED}`, "
                f"got {value!r}"
            )


def refuse_retired_write_keys(raw: dict[str, Any], source: str) -> None:
    """Refuse a retired write-posture leaf under ``config:``, then check the tier key.

    The flat ``control_system.writes_enabled`` and every
    ``control_system.connector.<type>.writes_enabled``, in any spelling. A
    document spelling a retired leaf beside ``control_system.writes`` is refused
    as spelling one key twice. A document spelling neither goes on to
    :func:`validate_tier_key_value`, so each caller — the parse point and the
    ``--set`` layer — checks the tier key's value too.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On a retired leaf, naming the ``control_system.writes``
            line to write, or on a tier key value
            :func:`validate_tier_key_value` refuses.
    """
    config = raw.get("config")
    found = _WriteSpellings()
    if isinstance(config, dict):
        _scan_writes(config, (), found)
    if isinstance(config, dict) and (found.flat or found.per_type):
        conflict = _write_spellings_conflict(config, found, source)
        if conflict is not None:
            raise conflict
        old = _retired_write_label(found)
        answer = retired_write_answer(config) or _NEVER
        several = found.flat + len(found.per_type) > 1
        if found.new:
            hand_fix = f"delete every `{RETIRED_WRITES_LEAF}`" if several else f"delete `{old}`"
        elif several:
            hand_fix = f"replace every `{RETIRED_WRITES_LEAF}` with one `{_WRITES_LABEL}: {answer}`"
        else:
            hand_fix = f"replace `{old}` with `{_WRITES_LABEL}: {answer}`"
        raise RetiredSpellingError(
            source,
            f"`{old}` is retired; a login's write ceiling is "
            f"`{_WRITES_LABEL}: {_NEVER} | {_ASKED} | {_ALLOWED}`",
            hand_fix=hand_fix,
            command_line=_set_pair(_WRITES_LABEL, answer),
        )
    validate_tier_key_value(raw, source)


# ── Retired per-tool policies for the governed tools ────────────────────────
#
# The write switch's slider (off / asked / allowed) decides whether a governed
# write asks a person first, so ``approval.tools.<tool>`` for one of those tools
# states a second answer nothing reads. It is refused here, at the single parse
# point. Every other tool keeps its policy.

#: Where the per-tool policies live under ``config:``, as path segments.
_APPROVAL_TOOLS_PATH = ("approval", "tools")

#: ``approval.tools``, as the messages spell it.
_APPROVAL_POLICY_LABEL = ".".join(_APPROVAL_TOOLS_PATH)


@functools.cache
def _framework_governed_tools() -> frozenset[str]:
    """Bare names of every framework tool the switch decides for, enabled by default or not.

    Read from the registry's one producer (``governed_write_tools``) over every
    framework server's own hook rules, so a tool that joins or leaves the
    governed set there joins or leaves it here. Imported lazily: the registry
    is a heavier module than this parse point otherwise needs.
    """
    from osprey.registry.mcp import FRAMEWORK_SERVERS, _hook_rule_to_dict, governed_write_tools

    servers = [
        {"enabled": True, "hooks_pre": [_hook_rule_to_dict(rule) for rule in sdef.hooks_pre]}
        for sdef in FRAMEWORK_SERVERS.values()
    ]
    return frozenset(tool.rsplit("__", 1)[-1] for tool in governed_write_tools(servers))


def _declared_governed_tools(raw: dict[str, Any]) -> set[str]:
    """Bare names of the tools *raw*'s own ``mcp_servers`` hand to the switch.

    A server's ``writes:`` tools (and the undeclared write-looking tools gated
    beside them) carry both write hooks. Malformed entries are skipped: the
    loader refuses them with its own message.
    """
    servers = raw.get("mcp_servers")
    if not isinstance(servers, dict):
        return set()
    from osprey.registry.mcp import _declared_write_rule_tools

    tools: set[str] = set()
    for name, spec in servers.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            continue
        perms = spec.get("permissions")
        perms = perms if isinstance(perms, dict) else {}
        perms = {
            k: [e for e in v if isinstance(e, str)] if isinstance(v, list) else []
            for k, v in perms.items()
            if k in ("allow", "ask")
        }
        writes = spec.get("writes")
        if isinstance(writes, list):
            declared = tuple(str(tool) for tool in writes if isinstance(tool, str))
            tools.update(_declared_write_rule_tools(name, declared, perms))
    return tools


def governed_policy_tools(raw: dict[str, Any]) -> frozenset[str]:
    """The bare tool names whose ``approval.tools`` policy *raw* may no longer state.

    The framework's governed tools plus the ones this same document's servers
    declare (:func:`_declared_governed_tools`). A login declares no
    servers, so the framework set is what applies there.
    """
    return _framework_governed_tools() | _declared_governed_tools(raw)


def _governed_policy_spellings(
    config: dict, governed: frozenset[str], prefix: tuple[str, ...] = ()
) -> Iterator[str]:
    """Every tool in *governed* with an ``approval.tools.<tool>`` under *config*.

    Every spelling is read: dotted, nested or mixed.
    """
    depth = len(_APPROVAL_TOOLS_PATH)
    for key, value in config.items():
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if len(path) == depth + 1 and path[:depth] == _APPROVAL_TOOLS_PATH:
            if path[depth] in governed:
                yield path[depth]
        elif (
            len(path) <= depth
            and path == _APPROVAL_TOOLS_PATH[: len(path)]
            and isinstance(value, dict)
        ):
            yield from _governed_policy_spellings(value, governed, path)


def refuse_retired_approval_policies(raw: dict[str, Any], source: str) -> None:
    """Refuse ``approval.tools.<tool>`` under ``config:`` for a governed tool.

    The governed set is :func:`governed_policy_tools` of *raw*. Every other
    tool's policy, and every other ``approval.*`` key, is left to the schema.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first such policy, naming the slider.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    tool = next(_governed_policy_spellings(config, governed_policy_tools(raw)), None)
    if tool is not None:
        raise RetiredSpellingError(
            source,
            f"`{_APPROVAL_POLICY_LABEL}.{tool}` is retired; the write switch's slider on "
            "the control-target chip (off / asked / allowed) decides whether a governed write "
            "asks, so a per-tool policy for it is not read",
            hand_fix="delete it",
            command_line="drop the pair",
        )


#: The retired list of extra write tools under ``config:``.
_WRITE_TOOLS_PATH = (_CONTROL_SYSTEM, "write_tools")


def refuse_retired_write_tools(raw: dict[str, Any], source: str) -> None:
    """Refuse a non-empty ``control_system.write_tools`` under ``config:``, any spelling.

    A facility server's write tools are its ``mcp_servers.<server>.writes``
    list. Nothing gates a tool listed here, so the list is refused rather than
    ignored.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: When the list is spelled and not empty.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    section = _expand_config(config).get(_CONTROL_SYSTEM)
    tools = section.get(_WRITE_TOOLS_PATH[1]) if isinstance(section, dict) else None
    if not tools:
        return
    listed = (
        " (" + ", ".join(f"`{tool}`" for tool in tools) + ")" if isinstance(tools, list) else ""
    )
    label = ".".join(_WRITE_TOOLS_PATH)
    raise RetiredSpellingError(
        source,
        f"`{label}`{listed} is retired; a facility server's write tools are named by "
        "`mcp_servers.<server>.writes`",
        hand_fix=f"move each tool to its server's `writes:` list and delete `{label}`",
        command_line="name the tools in the server's `writes:` list instead",
    )


# ── Tier pins nothing reads ─────────────────────────────────────────────────
#
# A login's access is ``default_tier``, ``users[].tier`` and
# ``authorization.roles.<r>.tier``. Under any other name the pin is not read and
# the login gets the default or inherited tier, which may write where the pin
# said it must not.

#: Where the roster lives under ``config:``, as path segments.
_WEB_TERMINALS = ("modules", "web_terminals")

#: The retired spelling of a login's or a role's ``tier``.
_RETIRED_TIER_LEAF = "persona"  # retired-spelling

#: The retired spelling of ``modules.web_terminals.default_tier``.
_RETIRED_DEFAULT_TIER_LEAF = "default_persona"  # retired-spelling


def _spelled_leaves(
    mapping: dict, prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Every ``(path, value)`` a ``config:`` mapping spells, dotted keys split.

    A path spelled twice is yielded twice, so no spelling hides another.
    """
    for key, value in mapping.items():
        if not isinstance(key, str):
            continue
        path = prefix + tuple(key.split("."))
        if isinstance(value, dict) and value:
            yield from _spelled_leaves(value, path)
        else:
            yield path, value


def refuse_retired_tier_pins(raw: dict[str, Any], source: str) -> None:
    """Refuse a login's tier pinned under its retired name, any spelling.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first such pin, naming the key to write.
    """
    config = raw.get("config")
    if not isinstance(config, dict):
        return
    label = ".".join(_WEB_TERMINALS)
    depth = len(_WEB_TERMINALS)
    for path, value in _spelled_leaves(config):
        if path[:depth] != _WEB_TERMINALS:
            continue
        rel = path[depth:]
        if rel == (_RETIRED_DEFAULT_TIER_LEAF,):
            raise RetiredSpellingError(
                source,
                f"`{label}.{_RETIRED_DEFAULT_TIER_LEAF}` is retired",
                hand_fix=f"spell it `{label}.default_tier`",
                command_line=_set_pair(f"{label}.default_tier", value),
            )
        if rel == ("users",) and isinstance(value, list):
            pinned = next(
                (e for e in value if isinstance(e, dict) and _RETIRED_TIER_LEAF in e), None
            )
            if pinned is None:
                continue
            old = f"{label}.users[name={pinned.get('name')!r}].{_RETIRED_TIER_LEAF}"
        elif (
            len(rel) > 3 and rel[:2] == ("authorization", "roles") and rel[-1] == _RETIRED_TIER_LEAF
        ):
            old = f"{label}.{'.'.join(rel)}"
        else:
            continue
        raise RetiredSpellingError(
            source,
            f"`{old}` is retired; nothing reads it, so the login would get another tier than "
            "the one it names",
            hand_fix="spell the key `tier:`",
            command_line=f"spell `tier` in the pair instead of `{_RETIRED_TIER_LEAF}`",
        )


def refuse_unsafe_spellings(raw: dict[str, Any], source: str) -> None:
    """Refuse every spelling whose being ignored would weaken write safety.

    The retired write keys, a governed tool's own approval policy, a list of
    write tools no server declares, a login's tier under its retired name, and
    a server key nothing reads. Run at the
    parse point on every file — the root profile, a login file, an ``extends``
    parent, a host variant — on the ``--set`` layer and on a settings-page
    change line, so a spelling is refused wherever it is written.

    Args:
        raw: One raw profile mapping; not changed.
        source: How to name the document in the error.

    Raises:
        BuildProfileError: On the first such spelling.
    """
    from .build_profile_servers import refuse_config_server_spellings

    refuse_retired_write_keys(raw, source)
    refuse_retired_approval_policies(raw, source)
    refuse_retired_write_tools(raw, source)
    refuse_retired_tier_pins(raw, source)
    refuse_config_server_spellings(raw, source)


def refuse_layer_file_spellings(root_dir: Path) -> None:
    """Read every login file of the deployment at *root_dir* through the parse point.

    A command that judges the whole deployment merges a login file over the
    root only when it renders that login, so an unsafe spelling in one is
    refused here, before anything is rendered, naming the file.

    Args:
        root_dir: The deployment repo, the directory holding ``profile.yml``.

    Raises:
        BuildProfileError: On the first unsafe spelling, or a file that is
            not valid YAML.
    """
    from .profile_root import layer_files

    for _kind, path in layer_files(root_dir):
        _read_profile_document(path, path.relative_to(root_dir).as_posix())


def _read_profile_document(path: Path, source: str | None = None) -> Any:
    """Read one raw profile-YAML document.

    Args:
        path: File to read.
        source: How to name the file in error messages (defaults to ``path``).

    Returns:
        The parsed document — normalized in place when it is a mapping.

    Raises:
        BuildProfileError: On invalid YAML.
    """
    return _parse_profile_document(
        path.read_text(encoding="utf-8"), str(path) if source is None else source
    )


def _parse_profile_document(text: str, source: str, *, record: bool = False) -> Any:
    """Parse one raw profile-YAML document.

    The only YAML parse of a profile document in the pipeline (pinned
    by a guard test), reached from files through :func:`_read_profile_document`
    and directly for a document that exists only as text — the profile the
    emitter would write. Mapping-shape checks stay with the callers so each
    keeps naming its own layer ("Override must be a YAML mapping", ...); a
    non-mapping document is returned exactly as parsed.

    Args:
        text: The document.
        source: How to name it in error messages.
        record: The document is OSPREY's own record of what a preset once
            produced, not a file anyone configures, so its spellings are
            read, not refused.

    Returns:
        The parsed document — normalized in place when it is a mapping.

    Raises:
        BuildProfileError: On invalid YAML, or an unsafe spelling.
    """
    try:
        raw = yaml_loader.safe_load(text)
    except yaml.YAMLError as e:
        raise BuildProfileError(f"Invalid YAML in {source}: {e}") from e
    if isinstance(raw, dict):
        _normalize_empty_collections(raw)
        if not record:
            refuse_unsafe_spellings(raw, source)
    return raw
