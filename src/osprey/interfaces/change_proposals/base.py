"""The deployment's files at the base branch, and what they say of one change line.

:func:`fetch_tree` copies the files a line can land in, and every further file
the bounded build checks read, from the forge into a scratch directory laid
out as the deployment's profile directory. Nothing else is fetched: a host's
``.env.variant`` is host-local and never part of the tree.

A line's **file fact** is what its target file says at base, one shape per
kind of target:

* a config key: ``{"set": bool, "value": <value or None>}`` — whether the file
  the line lands in (``profile.yml`` or the sender's person file) sets the
  leaf, and to what;
* a skill or a watchdog switch: ``{"on": bool}``;
* a limits entry: ``{"entry": <entry or None>}``, the entry with every field
  the loader defaults filled in, so an entry that leaves a default out equals
  one that spells it;
* an instruction text: ``{"text": <base fact or None>}``, the base fact (the
  one function, :func:`~osprey.cli.templates.claude_code.base_fact`) of the
  deployment's file for the piece, else of the bundled source installed with
  OSPREY; ``None`` when neither exists. A bundled source that an OSPREY
  upgrade moved counts as moved like any other base.

:func:`moved` compares a fact with the one recorded on the line or decision.
A recorded fact may be a file fact, or the render's form
(``{"value": ..., "sources": [...]}``) a terminal records without a forge; a
leaf the render shows as inherited or defaulted is expected absent from the
file, and absent against absent is unchanged. :data:`UNCHECKED` is always
moved.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from osprey.apps.sdk.forge import Forge
from osprey.repo_layout import entry
from osprey.settings_changes.handles import (
    LIMITS,
    PERSON_SKILL,
    PERSON_TEXT,
    SKILLS,
    TEXT,
    WATCHDOG,
    FileKind,
    handle_of,
    text_handle_of,
)
from osprey.settings_changes.judge import SOURCES_FIELD
from osprey.settings_changes.model import UNCHECKED, Line

__all__ = [
    "LIMITS_FILE",
    "PROFILE_FILE",
    "BaseTree",
    "Place",
    "config_leaf",
    "entry_of",
    "fetch_tree",
    "file_fact",
    "limits_entries",
    "moved",
    "skill_names",
    "target_file",
]

#: The deployment profile, inside the profile directory.
PROFILE_FILE = entry("profile.yml").path
#: The deployment's limits file, inside the profile directory.
LIMITS_FILE = "facility/limits.yaml"
#: The folders fetched whole: access levels, person files, applications and the
#: agent's sources (skills, agents, rules, hooks and each watchdog's folder).
_FOLDERS = ("tiers", "users", "apps", "agent")
#: The folder fetched when the profile names artifact extension types.
_PROJECT_FOLDER = "ops/project"
_EXTENSION_TYPES = "extension_types"

#: The fields of a limits entry and the value an entry that leaves one out holds.
_LIMIT_DEFAULTS: Mapping[str, Any] = {
    "min_value": None,
    "max_value": None,
    "max_step": None,
    "writable": None,
    "confirm": True,
}


@dataclass(frozen=True, slots=True)
class Place:
    """Where the deployment sits in the repository.

    Attributes:
        profile_dir: The profile directory, relative to the repository root;
            empty for the root itself.
    """

    profile_dir: str = ""

    @classmethod
    def of(cls, text: str) -> Place:
        """The place named by ``text``; ``.`` or empty is the repository root."""
        parts = [part for part in PurePosixPath(text.strip() or ".").parts if part not in ("", ".")]
        if any(part == ".." for part in parts) or text.strip().startswith("/"):
            raise ValueError(f"the profile directory {text!r} is not inside the repository")
        return cls("/".join(parts))

    def repo_path(self, relative: str) -> str:
        """``relative`` (inside the profile directory) as a path in the repository."""
        return f"{self.profile_dir}/{relative}" if self.profile_dir else relative

    def relative(self, repo_path: str) -> str | None:
        """A repository path as a path inside the profile directory, or ``None``."""
        if not self.profile_dir:
            return repo_path
        prefix = self.profile_dir + "/"
        return repo_path[len(prefix) :] if repo_path.startswith(prefix) else None


@dataclass(frozen=True, slots=True)
class BaseTree:
    """The fetched files, written under ``root`` as the profile directory.

    Attributes:
        root: The scratch directory standing in for the profile directory.
        present: Every fetched file, by its path inside the profile directory.
    """

    root: Path
    present: frozenset[str]

    def exists(self, relative: str) -> bool:
        """Whether ``relative`` exists at base."""
        return relative in self.present

    def text(self, relative: str) -> str:
        """The file's text as it stands in the scratch tree; empty when absent."""
        path = self.root / relative
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def document(self, relative: str) -> Any:
        """The file parsed as YAML; ``None`` when absent or empty."""
        text = self.text(relative)
        return yaml.safe_load(text) if text.strip() else None


def _write(root: Path, relative: str, data: bytes) -> None:
    target = (root / relative).resolve()
    if root.resolve() not in target.parents:
        raise ValueError(f"the forge named a file outside the profile directory: {relative!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def _triggers_file(profile: str) -> str | None:
    """The ``dispatch.triggers`` file the profile names, inside the profile directory.

    ``None`` when the profile names none, or names one that is not a relative
    ``.yml``/``.yaml`` path staying inside the profile directory.
    """
    try:
        document = yaml.safe_load(profile) if profile.strip() else None
    except yaml.YAMLError:
        return None
    named = _mapping(_mapping(document).get("dispatch")).get("triggers")
    if not isinstance(named, str) or not named.strip():
        return None
    path = PurePosixPath(named.strip())
    if path.is_absolute() or ".." in path.parts or path.suffix not in (".yml", ".yaml"):
        return None
    return path.as_posix()


def fetch_tree(forge: Forge, base: str, place: Place, root: Path) -> BaseTree:
    """Copy the deployment's files at ``base`` into ``root``.

    ``profile.yml``, the limits file, the ``dispatch.triggers`` file the
    profile names (a relative ``.yml``/``.yaml`` path inside the profile
    directory), and every file under ``tiers/``, ``users/``, ``apps/`` and
    ``agent/`` (and ``ops/project/`` when the profile names artifact extension
    types).

    Raises:
        ForgeError: The forge refused a read.
        ValueError: The forge named a file outside the profile directory.
    """
    present: set[str] = set()
    for relative in (PROFILE_FILE, LIMITS_FILE):
        data = forge.read(place.repo_path(relative), base)
        if data is not None:
            _write(root, relative, data)
            present.add(relative)
    profile = (root / PROFILE_FILE).read_text(encoding="utf-8") if PROFILE_FILE in present else ""
    triggers = _triggers_file(profile)
    if triggers is not None:
        data = forge.read(place.repo_path(triggers), base)
        if data is not None:
            _write(root, triggers, data)
            present.add(triggers)
    folders = [*_FOLDERS, _PROJECT_FOLDER] if _EXTENSION_TYPES in profile else list(_FOLDERS)
    for folder in folders:
        for repo_path, data in forge.files(place.repo_path(folder), base).items():
            inside = place.relative(repo_path)
            if inside is None:
                continue
            _write(root, inside, data)
            present.add(inside)
    return BaseTree(root=root, present=frozenset(present))


# ---------------------------------------------------------------------------
# Facts


def target_file(line: Line, sender: str) -> str:
    """The file ``line`` lands in, inside the profile directory.

    A person's own text lands in the sender's context directory; any other
    instruction text in the piece's deployment file (``agent/rules/<name>.md``,
    the shared base text in ``agent/context/base.md``). The path is derived
    from the handle and the sender, never from anything a caller sends.
    """
    kind = FileKind(line.file_kind)
    if kind is FileKind.PERSON:
        return f"users/{sender}.yml"
    if kind is FileKind.LIMITS:
        return LIMITS_FILE
    if kind is FileKind.AGENT:
        return _text_target(line, sender)
    return PROFILE_FILE


def _text_target(line: Line, sender: str) -> str:
    from osprey.cli.profile_conventions import (
        PER_USER_CONTEXT_DIRNAME,
        PERSON_TEXT_FILENAME,
        bundled_piece_target,
        display_path,
    )

    found = text_handle_of(line.handle)
    if found is None:
        raise ValueError(f"`{line.handle}` is not an instruction-text line")
    kind, name = found
    if kind is PERSON_TEXT:
        return display_path(PER_USER_CONTEXT_DIRNAME, sender, PERSON_TEXT_FILENAME)
    return bundled_piece_target(name)


def _text_fact(line: Line, sender: str, tree: BaseTree) -> str | None:
    """The base fact of the piece's text at base: its file, else the bundled source."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces
    from osprey.cli.templates.claude_code import base_fact, bundled_base_fact

    relative = target_file(line, sender)
    if tree.exists(relative):
        return base_fact(tree.text(relative))
    found = handle_of(line.handle)
    piece = instruction_pieces().get(found[1]) if found and found[0] is TEXT else None
    return bundled_base_fact(piece) if piece is not None and piece.kind == "authored" else None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def config_leaf(config: Mapping[str, Any], dotted: str) -> tuple[bool, Any]:
    """Whether ``config`` sets ``dotted``, in any spelling, and to what."""
    if dotted in config:
        return True, config[dotted]
    for key, value in config.items():
        if isinstance(key, str) and dotted.startswith(key + ".") and isinstance(value, Mapping):
            found = config_leaf(value, dotted[len(key) + 1 :])
            if found[0]:
                return found
    return False, None


def skill_names(value: Any) -> list[str]:
    """The names in a ``skills:`` list (an entry may be a name or a one-key mapping)."""
    if not isinstance(value, list):
        return []
    names = []
    for item in value:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, Mapping) and len(item) == 1:
            names.append(str(next(iter(item))))
    return names


def entry_of(row: Any) -> dict[str, Any] | None:
    """A limits entry with every defaulted field filled in; ``None`` for no entry."""
    if row is None:
        return None
    found = _mapping(row)
    return {
        name: default if found.get(name) is None else found.get(name)
        for name, default in _LIMIT_DEFAULTS.items()
    }


def limits_entries(tree: BaseTree) -> dict[str, Mapping[str, Any]]:
    """The limits file's records at base, by address, read as the build reads them."""
    from osprey_facility.validate import limit_records

    document = tree.document(LIMITS_FILE)
    return limit_records({"limits": document if isinstance(document, Mapping) else {}})


def file_fact(line: Line, sender: str, tree: BaseTree) -> dict[str, Any]:
    """What ``line``'s target file says at base, as a file fact."""
    if FileKind(line.file_kind) is FileKind.AGENT:
        return {"text": _text_fact(line, sender, tree)}
    document = _mapping(tree.document(target_file(line, sender)))
    found = handle_of(line.handle)
    if found is None:
        is_set, value = config_leaf(_mapping(document.get("config")), line.handle)
        return {"set": is_set, "value": value if is_set else None}
    kind, name = found
    if kind is SKILLS or kind is PERSON_SKILL:
        return {"on": name in skill_names(document.get("skills"))}
    if kind is WATCHDOG:
        declared = _mapping(_mapping(document.get("watchdogs")).get(name))
        return {"on": declared.get("enabled") is True}
    assert kind is LIMITS
    return {"entry": entry_of(limits_entries(tree).get(name))}


def _expected(line: Line, recorded: Any, sender: str) -> Mapping[str, Any]:
    """The file fact ``recorded`` (or, with nothing recorded, the line's old value) implies."""
    fact = _mapping(recorded)
    found = handle_of(line.handle)
    if found is None:
        if "set" in fact:
            return fact
        sources = fact.get(SOURCES_FIELD)
        value = fact.get("value", line.old) if fact else line.old
        if isinstance(sources, Iterable) and not isinstance(sources, str):
            label = target_file(line, sender)
            is_set = any(isinstance(s, str) and s.split(":")[0] == label for s in sources)
            return {"set": is_set, "value": value if is_set else None}
        return {"value": value}
    kind, _name = found
    if kind is TEXT or kind is PERSON_TEXT:
        if "text" in fact:
            return {"text": fact["text"]}
        return {"text": _old_text_fact(line.old)}
    if kind is LIMITS:
        if "entry" in fact:
            return {"entry": entry_of(fact["entry"])}
        return {"entry": entry_of(fact.get("value", line.old) if fact else line.old)}
    if "on" in fact:
        return fact
    return {"on": (fact.get("value", line.old) if fact else line.old) is True}


def _old_text_fact(old: Any) -> str | None:
    """The base fact of a line's old text, which is a piece's source."""
    from osprey.cli.templates.claude_code import base_fact

    return base_fact(old) if isinstance(old, str) else None


def moved(line: Line, recorded: Any, fact: Mapping[str, Any], sender: str) -> bool:
    """Whether the base moved from what was ``recorded`` to ``fact``.

    A config leaf recorded without its sources is moved only when the file
    sets it to another value: a leaf the file leaves to an access level or the
    default is not.
    """
    if recorded == UNCHECKED:
        return True
    expected = _expected(line, recorded, sender)
    if "text" in fact:
        return bool(expected.get("text") != fact["text"])
    if "entry" in fact:
        return entry_of(expected.get("entry")) != entry_of(fact["entry"])
    if "on" in fact:
        return bool(expected.get("on")) != bool(fact["on"])
    if "set" not in expected:
        return bool(fact["set"]) and fact["value"] != expected.get("value")
    if bool(expected["set"]) != bool(fact["set"]):
        return True
    return bool(fact["set"]) and expected.get("value") != fact["value"]
