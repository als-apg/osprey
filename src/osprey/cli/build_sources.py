"""Where each ``config:`` leaf of a resolved profile came from.

The profile stage of the build's provenance record. A :class:`ConfigProvenance`
accumulator rides along the real merge — ``extends`` resolution, the deep
merge, ``exclude:`` subtraction, the layer delta, a narrow login's
composition, the login seal and the attachment facts — and each step that
makes a value records, for the dotted leaves it touched, where the value came
from. Nothing is re-derived beside the merge: a step that does not run records
nothing, and a leaf a later step removes is forgotten with it.

A source is one of:

* ``<path>:<line>`` — the profile file and line that spell the leaf (the
  deployment's ``profile.yml``, a host variant, a login file, a local
  ``extends`` base); the path is relative to the profile root once one is
  anchored;
* ``preset:<name>`` — a bundled preset reached by name or through ``extends``;
* ``derived:<step>`` — a merge step that sets the value itself
  (``derived:login-seal``, ``derived:attachment``, ``derived:set``).

A leaf holds one source, except a list several layers contributed to (string
lists union across layers, and ``exclude:`` takes entries away), which lists
each contributor in merge order. The top-level profile fields — ``provider``,
``model``, ``web_panels`` and every other key outside ``config:`` — record the
line of the layer that last stated them, so a later stage that derives a value
from one can name it. Each entry of the ``skills`` field also records the layer
that first turned it on, so a skill a person file adds over its access level
names that file even though the whole list names the last layer stating it.

Lines come from a ``yaml.compose`` pass over each layer's text. Dotted, nested
and partly nested ``config:`` spellings fold to one dotted key, as the merge
reads them; a retired spelling the parse rewrites is recorded under the key it
is rewritten to.

With no accumulator every merge function behaves exactly as without this
module.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from osprey.utils.workspace import USERS_DIRNAME

__all__ = [
    "ConfigProvenance",
    "ProfileLayer",
    "ProfileLines",
    "ProvenanceSnapshot",
    "config_leaves",
    "profile_lines",
]

#: The profile keys that are not fields: the config block, and the two keys
#: resolution consumes.
_NOT_FIELDS = frozenset({"config", "extends", "exclude"})

#: The source prefix of a value a merge step sets.
DERIVED_PREFIX = "derived:"

#: The source prefix of a bundled preset.
PRESET_PREFIX = "preset:"

#: The profile field whose entries each record the layer that turned them on.
SKILLS_FIELD = "skills"


#: One recorded source: a rendered string, or a file and line rendered against
#: the profile root when read.
_Source = str | tuple[Path, int]


def config_leaves(config: Any) -> dict[str, Any]:
    """The dotted leaves of a ``config:`` block, whatever its spelling.

    Every key is split on ``.`` and nested mappings are walked, so
    ``a.b: 1``, ``a: {b: 1}`` and ``a: {b.c: 1}`` address ``a.b`` and ``a.b.c``
    alike. A scalar, a list or an empty mapping is a leaf. Lists are copied, so
    a snapshot does not move with a list a later step edits in place.

    Args:
        config: A ``config:`` block; anything but a mapping has no leaves.
    """
    leaves: dict[str, Any] = {}

    def walk(node: Mapping[Any, Any], prefix: tuple[str, ...]) -> None:
        for key, value in node.items():
            path = (*prefix, *str(key).split("."))
            if isinstance(value, dict) and value:
                walk(value, path)
            else:
                leaves[".".join(path)] = list(value) if isinstance(value, list) else value

    if isinstance(config, Mapping):
        walk(config, ())
    return leaves


@dataclass(frozen=True)
class ProfileLines:
    """The line of every key one profile document spells.

    Attributes:
        fields: Top-level key -> line.
        keys: Folded dotted ``config:`` path -> line of the key that ends it,
            for every leaf and every mapping on the way to one.
        exclusions: Dotted key named under ``exclude.config`` -> line.
        config: The line of the ``config:`` key, or ``None``.
    """

    fields: dict[str, int] = field(default_factory=dict)
    keys: dict[str, int] = field(default_factory=dict)
    exclusions: dict[str, int] = field(default_factory=dict)
    config: int | None = None

    def line_of(self, dotted: str) -> int:
        """The line that spells *dotted*, else its nearest spelled ancestor's.

        Falls back to the ``config:`` line, then to line 1, so a leaf a parse
        step placed (and no key spells) still names its document.
        """
        if dotted in self.keys:
            return self.keys[dotted]
        parts = dotted.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            head = ".".join(parts[:cut])
            if head in self.keys:
                return self.keys[head]
        return self.config if self.config is not None else 1


def _line(node: yaml.Node) -> int:
    return node.start_mark.line + 1


def _walk_config(node: yaml.MappingNode, prefix: tuple[str, ...], keys: dict[str, int]) -> None:
    for key_node, value_node in node.value:
        if not isinstance(key_node, yaml.ScalarNode):
            continue
        path = (*prefix, *str(key_node.value).split("."))
        keys.setdefault(".".join(path), _line(key_node))
        if isinstance(value_node, yaml.MappingNode) and value_node.value:
            _walk_config(value_node, path, keys)


def profile_lines(text: str) -> ProfileLines:
    """Read the line of every key a profile document spells.

    Args:
        text: The document's YAML text.

    Returns:
        The lines; empty for a document that is not a mapping.
    """
    root = yaml.compose(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    lines = ProfileLines()
    if not isinstance(root, yaml.MappingNode):
        return lines
    config_line: int | None = None
    for key_node, value_node in root.value:
        if not isinstance(key_node, yaml.ScalarNode):
            continue
        name = str(key_node.value)
        lines.fields.setdefault(name, _line(key_node))
        if name == "config":
            config_line = _line(key_node)
            if isinstance(value_node, yaml.MappingNode):
                _walk_config(value_node, (), lines.keys)
        elif name == "exclude" and isinstance(value_node, yaml.MappingNode):
            for sub_key, sub_value in value_node.value:
                if str(getattr(sub_key, "value", "")) != "config":
                    continue
                if isinstance(sub_value, yaml.MappingNode):
                    for entry, _removal in sub_value.value:
                        if isinstance(entry, yaml.ScalarNode):
                            lines.exclusions.setdefault(str(entry.value), _line(entry))
    return ProfileLines(lines.fields, lines.keys, lines.exclusions, config_line)


class ProfileLayer:
    """One document a merge step lays over what came before, with its origin.

    Exactly one origin is given: the file the document was read from, the
    bundled preset it is, or the name of the step that made it in memory. The
    document's leaves and fields are read when the layer is made, so a later
    in-place edit of the merged result does not change what the layer spelled.

    Args:
        document: The layer's parsed (normalized) document.
        path: The file it was read from.
        preset: The bundled preset it is.
        step: The step that made it, recorded as ``derived:<step>``.
    """

    def __init__(
        self,
        document: Mapping[str, Any],
        *,
        path: Path | None = None,
        preset: str | None = None,
        step: str | None = None,
    ) -> None:
        if sum(origin is not None for origin in (path, preset, step)) != 1:
            raise ValueError("a profile layer has exactly one origin: path, preset or step")
        self.path = None if path is None else Path(path)
        self.preset = preset
        self.step = step
        self.leaves: dict[str, Any] = config_leaves(document.get("config"))
        self.fields: dict[str, Any] = {
            str(key): value for key, value in document.items() if key not in _NOT_FIELDS
        }
        exclude = document.get("exclude")
        config_exclude = exclude.get("config") if isinstance(exclude, Mapping) else None
        self.exclusions: frozenset[str] = frozenset(
            str(key) for key in config_exclude or () if isinstance(config_exclude, Mapping)
        )

    @cached_property
    def _lines(self) -> ProfileLines:
        assert self.path is not None
        try:
            return profile_lines(self.path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return ProfileLines()

    def _whole(self) -> _Source | None:
        if self.preset is not None:
            return f"{PRESET_PREFIX}{self.preset}"
        if self.step is not None:
            return f"{DERIVED_PREFIX}{self.step}"
        return None

    def key_source(self, dotted: str) -> _Source:
        """Where this layer spells the ``config:`` leaf *dotted*."""
        whole = self._whole()
        if whole is not None:
            return whole
        assert self.path is not None
        return (self.path, self._lines.line_of(dotted))

    def field_source(self, name: str) -> _Source:
        """Where this layer spells the top-level field *name*."""
        whole = self._whole()
        if whole is not None:
            return whole
        assert self.path is not None
        return (self.path, self._lines.fields.get(name, 1))

    def exclusion_source(self, dotted: str) -> _Source:
        """Where this layer's ``exclude.config`` names *dotted*."""
        whole = self._whole()
        if whole is not None:
            return whole
        assert self.path is not None
        return (self.path, self._lines.exclusions.get(dotted, self._lines.fields.get("exclude", 1)))


@dataclass(frozen=True)
class ProvenanceSnapshot:
    """A document's leaves and fields at one moment, to compare a step against."""

    leaves: dict[str, Any]
    fields: dict[str, Any]


class ConfigProvenance:
    """The accumulator the merge records each leaf's sources into.

    Args:
        root: The directory file sources are rendered relative to; set later
            by the resolver once the profile root is known. A file outside it
            renders as its absolute path.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = root
        self._keys: dict[str, list[_Source]] = {}
        self._fields: dict[str, _Source] = {}
        self._skills: dict[str, _Source] = {}

    # ── recording ──────────────────────────────────────────────────────────

    @staticmethod
    def snapshot(document: Mapping[str, Any] | None) -> ProvenanceSnapshot:
        """The leaves and fields of *document* now."""
        if not isinstance(document, Mapping):
            return ProvenanceSnapshot({}, {})
        return ProvenanceSnapshot(
            config_leaves(document.get("config")),
            {
                str(key): copy.deepcopy(value)
                for key, value in document.items()
                if key not in _NOT_FIELDS
            },
        )

    def merge(
        self,
        before: ProvenanceSnapshot | None,
        after: Mapping[str, Any],
        layers: Sequence[ProfileLayer],
    ) -> None:
        """Record *layers*, merged in order over *before*, as *after* holds them.

        Each leaf a layer spells and *after* still holds takes that layer as its
        source; a list leaf whose earlier value was a list too (the merge
        unions the two) keeps its earlier sources and adds the layer's. A field
        a layer states takes that layer, unless the layer states it as null and
        *after* holds another value. Leaves and fields *after* no longer holds
        are forgotten.

        A ``skills`` entry *after* holds takes the first layer that states it
        while neither *before* nor an earlier layer held it; an entry already on
        keeps the layer that turned it on.
        """
        result = self.snapshot(after)
        current = dict(before.leaves) if before is not None else {}
        skills_on = set(_entries(before.fields.get(SKILLS_FIELD))) if before is not None else set()
        kept_skills = set(_entries(result.fields.get(SKILLS_FIELD)))
        for layer in layers:
            for dotted, value in layer.leaves.items():
                if dotted not in result.leaves:
                    continue
                self._put(
                    dotted,
                    layer.key_source(dotted),
                    union=isinstance(value, list) and isinstance(current.get(dotted), list),
                )
                current[dotted] = value
            for name, value in layer.fields.items():
                if name not in result.fields:
                    continue
                if value is None and result.fields[name] is not None:
                    continue
                self._fields[name] = layer.field_source(name)
            for entry in _entries(layer.fields.get(SKILLS_FIELD)):
                if entry in kept_skills and entry not in skills_on:
                    self._skills[entry] = layer.field_source(SKILLS_FIELD)
                skills_on.add(entry)
        self._prune(result)

    def exclusion(
        self,
        before: ProvenanceSnapshot,
        after: Mapping[str, Any],
        layers: Sequence[ProfileLayer],
    ) -> None:
        """Add the layer whose ``exclude.config`` took entries out of a list leaf."""
        result = self.snapshot(after)
        for dotted, value in result.leaves.items():
            if dotted in before.leaves and before.leaves[dotted] == value:
                continue
            spelling = [layer for layer in layers if dotted in layer.exclusions]
            source: _Source = (
                spelling[-1].exclusion_source(dotted) if spelling else f"{DERIVED_PREFIX}exclude"
            )
            self._put(dotted, source, union=isinstance(value, list))
        self._prune(result)

    def derive(
        self,
        before: ProvenanceSnapshot,
        after: Mapping[str, Any],
        step: str,
        *,
        forced: Iterable[str] = (),
    ) -> None:
        """Record ``derived:<step>`` for every leaf and field *step* set.

        A leaf is set when its value changed or it is new, or when it is one of
        *forced* — the keys the step pins whatever they held. A list the step
        added to keeps its earlier sources and adds the step.
        """
        self._changed(before, after, f"{DERIVED_PREFIX}{step}", forced=forced)

    def shorthand(self, before: ProvenanceSnapshot, after: Mapping[str, Any], name: str) -> None:
        """Record the line of the top-level shorthand *name* for the leaves its fold set."""
        source = self._fields.get(name, f"{DERIVED_PREFIX}{name}")
        self._changed(before, after, source)

    def settle(self, document: Mapping[str, Any]) -> None:
        """Forget every leaf and field the final *document* does not hold."""
        self._prune(self.snapshot(document))

    def _changed(
        self,
        before: ProvenanceSnapshot,
        after: Mapping[str, Any],
        source: _Source,
        *,
        forced: Iterable[str] = (),
    ) -> None:
        result = self.snapshot(after)
        pinned = set(forced)
        for dotted, value in result.leaves.items():
            earlier = before.leaves.get(dotted, _ABSENT)
            if dotted not in pinned and earlier is not _ABSENT and earlier == value:
                continue
            self._put(dotted, source, union=isinstance(value, list) and isinstance(earlier, list))
        for name, value in result.fields.items():
            if name not in before.fields or before.fields[name] != value:
                self._fields[name] = source
        self._prune(result)

    def _put(self, dotted: str, source: _Source, *, union: bool) -> None:
        sources = self._keys.get(dotted)
        if union and sources:
            if source not in sources:
                sources.append(source)
            return
        self._keys[dotted] = [source]

    def _prune(self, result: ProvenanceSnapshot) -> None:
        for dotted in [key for key in self._keys if key not in result.leaves]:
            del self._keys[dotted]
        for name in [key for key in self._fields if key not in result.fields]:
            del self._fields[name]
        kept_skills = set(_entries(result.fields.get(SKILLS_FIELD)))
        for entry in [key for key in self._skills if key not in kept_skills]:
            del self._skills[entry]

    # ── reading ────────────────────────────────────────────────────────────

    def _render(self, source: _Source) -> str:
        if isinstance(source, str):
            return source
        path, line = source
        if self.root is not None:
            try:
                rel = path.resolve().relative_to(Path(self.root).resolve())
            except ValueError:
                pass
            else:
                return f"{rel.as_posix()}:{line}"
        return f"{path.as_posix()}:{line}"

    def keys(self) -> dict[str, list[str]]:
        """Every recorded ``config:`` leaf and its sources, sorted by key."""
        return {
            dotted: [self._render(source) for source in self._keys[dotted]]
            for dotted in sorted(self._keys)
        }

    def sources(self, dotted: str) -> list[str]:
        """The sources of the ``config:`` leaf *dotted*; empty when none was recorded."""
        return [self._render(source) for source in self._keys.get(dotted, ())]

    def fields(self) -> dict[str, str]:
        """Every recorded top-level profile field and its source, sorted by name."""
        return {name: self._render(self._fields[name]) for name in sorted(self._fields)}

    def field_source(self, name: str) -> str | None:
        """The source of the top-level field *name*, or ``None``."""
        source = self._fields.get(name)
        return None if source is None else self._render(source)

    def person_skills(self) -> dict[str, str]:
        """Each ``skills`` entry a person file turned on, and that file's line, sorted.

        A person file is a ``users/<name>.yml`` directly under the profile root;
        with no root anchored, any ``users/<name>.yml``.
        """
        found: dict[str, str] = {}
        for entry in sorted(self._skills):
            source = self._skills[entry]
            if isinstance(source, tuple) and self._is_person_file(source[0]):
                found[entry] = self._render(source)
        return found

    def _is_person_file(self, path: Path) -> bool:
        if path.parent.name != USERS_DIRNAME:
            return False
        if self.root is None:
            return True
        return path.parent.parent.resolve() == Path(self.root).resolve()


def _entries(value: Any) -> list[str]:
    """The string entries of a list field; nothing for any other value."""
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, str)]


#: A sentinel for a leaf that was absent before a step.
_ABSENT = object()
