"""An accepted change written into the text of the deployment file it lands in.

:func:`apply_change` takes a file's text and the lines that land in it and
returns the file's new text. It reads and writes no file of the deployment:
the caller fetches the base text and commits what comes back.

The invariants:

* A config leaf in ``profile.yml`` is written by ``osprey set``'s writer
  (:func:`~osprey.cli.build_profile_resolve.write_back_cli_overrides`), one
  ``config.<key>=<value>`` pair per line, so a page line and ``osprey set`` of
  the same key leave byte-identical files and a retired spelling is refused
  there exactly as on the command line.
* Every other edit is a ruamel round-trip edit: comments, key order and
  quoting are kept, and one key changed is one hunk of diff.
* A person file only turns skills on: a skill line adds or removes the name,
  never a removal mark. A missing person file is created from nothing.
* The limits file has one entry per line edited, added or removed. Fields the
  line does not name are kept; a field set to ``None`` is taken out (its
  default applies). An edited limits file is the deployment's own, so OSPREY's
  bundled-file header line is dropped.
* An instruction-text line replaces the body of the piece's file and keeps its
  frontmatter bytes as they are: frontmatter is never a change target. The
  first copy of a bundled piece is created naming the base fact of the bundled
  source it replaces (``based_on``); a person's own text has no frontmatter.

The ruamel and build-profile imports are made inside the functions, so
importing the package stays light.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from osprey.repo_layout import entry
from osprey.settings_changes.handles import (
    LIMITS,
    PERSON_SKILL,
    PERSON_TEXT,
    SKILLS,
    WATCHDOG,
    FileKind,
    handle_of,
    text_handle_of,
)
from osprey.settings_changes.model import Line, thaw

__all__ = ["ApplyError", "apply_change"]

#: The key of the limits file's entry list, and of an entry's channel.
_RECORDS, _ADDRESS = "records", "address"
_SKILLS, _CONFIG, _WATCHDOGS, _ENABLED = "skills", "config", "watchdogs", "enabled"
_PROFILE_FILE = entry("profile.yml").path
#: How a person file is named when a refusal names its document.
_PERSON_SOURCE = "users/<name>.yml"


class ApplyError(ValueError):
    """A change line that cannot be written into the file it was given."""


def apply_change(text: str, file_kind: FileKind, lines: Sequence[Line]) -> str:
    """The text of a ``file_kind`` file after ``lines`` are written into it.

    Args:
        text: The file's text; empty for a file that does not exist yet.
        file_kind: The file the text is.
        lines: The change lines landing in the file, applied in order.

    Returns:
        The new text; ``text`` itself when there are no lines.

    Raises:
        ApplyError: On a line for another file, a switch that is not
            ``True``/``False``, an undeclared watchdog, a limits entry to
            remove that the file does not have, a text that is not a
            mapping, or an instruction text that is not a body (not a
            string, or opening with frontmatter) or names no piece.
        BuildProfileError: On a retired spelling.
    """
    file_kind = FileKind(file_kind)
    for line in lines:
        if line.file_kind is not file_kind:
            raise ApplyError(
                f"`{line.handle}` lands in the {line.file_kind} file, not the {file_kind} file"
            )
    if not lines:
        return text
    if file_kind is FileKind.PROFILE:
        return _apply_profile(text, lines)
    if file_kind is FileKind.PERSON:
        return _apply_person(text, lines)
    if file_kind is FileKind.AGENT:
        return _apply_text(text, lines)
    return _apply_limits(text, lines)


# -- shared ---------------------------------------------------------------------


def _yaml_for(text: str) -> Any:
    """The round-trip handle that writes ``text`` back unchanged.

    The shared handle (the layout every file OSPREY writes has) is tried first,
    then the one that keeps list items at their parent key's column; when
    neither round-trips the text, the shared handle is used.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    from osprey.utils.config_writer import _yaml

    flush = YAML(typ="rt")
    flush.preserve_quotes = True
    flush.width = _yaml.width
    flush.indent(mapping=2, sequence=2, offset=0)
    for handle in (_yaml, flush):
        try:
            if _dump(handle, handle.load(text)) == text:
                return handle
        except YAMLError:
            continue
    return _yaml


def _dump(handle: Any, data: Any) -> str:
    out = io.StringIO()
    handle.dump(data, out)
    return out.getvalue()


def _load(handle: Any, text: str, file_kind: FileKind) -> Any:
    """``text`` as a round-trip mapping; an empty text is an empty mapping."""
    from ruamel.yaml import CommentedMap

    data = handle.load(text) if text.strip() else None
    if data is None:
        return CommentedMap()
    if not isinstance(data, CommentedMap):
        raise ApplyError(f"the {file_kind} file is not a mapping")
    return data


def _put(mapping: Any, key: str, value: Any) -> None:
    from osprey.utils.config_writer import anchored_put

    anchored_put(mapping, key, value)


def _switch(line: Line) -> bool:
    if not isinstance(line.new, bool):
        raise ApplyError(f"`{line.handle}` is switched with true or false, not {line.new!r}")
    return line.new


def _switch_skill(data: Any, name: str, on: bool) -> None:
    """Turn skill ``name`` on (appended) or off (removed) in ``data``'s skills list."""
    from ruamel.yaml import CommentedSeq

    from osprey.utils.config_writer import anchored_append

    skills = data.get(_SKILLS)
    if skills is None:
        if not on:
            return
        skills = CommentedSeq()
        _put(data, _SKILLS, skills)
    if not isinstance(skills, list):
        raise ApplyError("`skills:` is not a list of skill names")
    if on and name not in skills:
        anchored_append(skills, name)
    elif not on:
        while name in skills:
            index = skills.index(name)
            _remove(skills, index, last=index == len(skills) - 1)


def _remove(container: Any, at: Any, *, last: bool) -> None:
    """Remove ``container[at]``, keeping the comment block that trails it.

    ``last`` says ``at`` is the container's final item, the one ruamel hangs
    the trailing comment block on.
    """
    from osprey.utils.config_writer import _attach_section_comment, _steal_section_comment

    block = _steal_section_comment(container) if last else None
    del container[at]
    if block and len(container):
        _attach_section_comment(container, block)


# -- profile.yml ----------------------------------------------------------------


def _apply_profile(text: str, lines: Sequence[Line]) -> str:
    keys = [line for line in lines if handle_of(line.handle) is None]
    if keys:
        text = _write_config_leaves(text, keys)
    handles = [line for line in lines if handle_of(line.handle) is not None]
    if not handles:
        return text
    handle = _yaml_for(text)
    data = _load(handle, text, FileKind.PROFILE)
    for line in handles:
        kind, name = handle_of(line.handle)  # type: ignore[misc]
        if kind is SKILLS:
            _switch_skill(data, name, _switch(line))
        elif kind is WATCHDOG:
            _switch_watchdog(data, name, _switch(line))
        else:
            raise ApplyError(f"`{line.handle}` does not land in profile.yml")
    return _dump(handle, data)


def _write_config_leaves(text: str, lines: Sequence[Line]) -> str:
    """``text`` after ``osprey set``'s writer writes each line's config leaf.

    Each value is spelled as JSON, which the writer reads as YAML, so a text
    value is never re-read as a bool or a number.
    """
    from osprey.cli.build_profile_resolve import write_back_cli_overrides

    pairs = tuple(
        f"{_CONFIG}.{line.handle}={json.dumps(thaw(line.new), ensure_ascii=False)}"
        for line in lines
    )
    with tempfile.TemporaryDirectory(prefix="osprey-apply-") as scratch:
        profile = Path(scratch) / _PROFILE_FILE
        profile.write_text(text, encoding="utf-8")
        write_back_cli_overrides(profile, set_pairs=pairs)
        return profile.read_text(encoding="utf-8")


def _switch_watchdog(data: Any, name: str, on: bool) -> None:
    block = data.get(_WATCHDOGS)
    entry = block.get(name) if isinstance(block, Mapping) else None
    if not isinstance(entry, Mapping):
        raise ApplyError(f"watchdog `{name}` is not declared under `watchdogs:` in profile.yml")
    _put(entry, _ENABLED, on)


# -- users/<name>.yml -------------------------------------------------------------


def _apply_person(text: str, lines: Sequence[Line]) -> str:
    from ruamel.yaml import CommentedMap

    from osprey.cli.build_profile_document import refuse_retired_spellings

    handle = _yaml_for(text)
    data = _load(handle, text, FileKind.PERSON)
    for line in lines:
        found = handle_of(line.handle)
        if found is not None:
            kind, name = found
            if kind is not PERSON_SKILL:
                raise ApplyError(f"`{line.handle}` does not land in a person file")
            _switch_skill(data, name, _switch(line))
            continue
        value = thaw(line.new)
        refuse_retired_spellings({_CONFIG: {line.handle: value}}, _PERSON_SOURCE)
        config = data.get(_CONFIG)
        if config is None:
            config = CommentedMap()
            config[line.handle] = value
            _put(data, _CONFIG, config)
        elif isinstance(config, Mapping):
            _put(config, line.handle, value)
        else:
            raise ApplyError("`config:` in the person file is not a mapping")
    return _dump(handle, data)


# -- instruction text -------------------------------------------------------------


def _apply_text(text: str, lines: Sequence[Line]) -> str:
    """``text`` with its body replaced by each line's new body, in order.

    The frontmatter block the file opens with is kept byte for byte. A file
    that does not exist yet is a person's own text (body only), or the first
    copy of a bundled piece (body under ``based_on`` naming the bundled
    source's base fact).
    """
    from osprey.cli.templates.claude_code import _FRONTMATTER, bundled_base_fact, piece_form

    for line in lines:
        found = text_handle_of(line.handle)
        if found is None:
            raise ApplyError(f"`{line.handle}` does not land in an instruction-text file")
        kind, name = found
        body = thaw(line.new)
        if not isinstance(body, str):
            raise ApplyError(f"`{line.handle}` takes the whole text, not {type(body).__name__}")
        if _FRONTMATTER.match(body):
            raise ApplyError(f"`{line.handle}` opens with frontmatter, which is never changed")
        if text:
            match = _FRONTMATTER.match(text)
            text = (match.group(0) if match else "") + body
        elif kind is PERSON_TEXT:
            text = body
        else:
            text = piece_form(body, bundled_base_fact(_bundled_piece(name, line.handle)))
    return text


def _bundled_piece(name: str, handle: str) -> Any:
    """The bundled piece ``name``, whose first deployment copy a line creates."""
    from osprey.agent_runner.build_artifacts.catalog import instruction_pieces

    piece = instruction_pieces().get(name)
    if piece is None:
        raise ApplyError(f"`{handle}` names no piece of OSPREY's and the deployment has no file")
    return piece


# -- the limits file --------------------------------------------------------------


def _header_pattern() -> re.Pattern[str]:
    """OSPREY's bundled-file header line, for any facility name."""
    from osprey.facility.bundled import header_line

    marker = "FACILITY"
    return re.compile(re.escape(header_line(marker)).replace(marker, r"\S+"))


def _drop_header(text: str) -> str:
    first, newline, rest = text.partition("\n")
    return rest if _header_pattern().fullmatch(first) else text


def _apply_limits(text: str, lines: Sequence[Line]) -> str:
    text = _drop_header(text)
    for line in lines:
        kind_name = handle_of(line.handle)
        if kind_name is None or kind_name[0] is not LIMITS:
            raise ApplyError(f"`{line.handle}` does not land in the limits file")
        text = _apply_limit(text, kind_name[1], line.new)
    return text


def _apply_limit(text: str, address: str, new: Any) -> str:
    """``text`` with ``address``'s entry set to ``new``, or removed when ``None``."""
    from ruamel.yaml import CommentedMap, CommentedSeq

    from osprey.utils.config_writer import anchored_append

    handle = _yaml_for(text)
    data = _load(handle, text, FileKind.LIMITS)
    records = data.get(_RECORDS)
    if records is None:
        records = CommentedSeq()
        _put(data, _RECORDS, records)
    if not isinstance(records, list):
        raise ApplyError("`records:` in the limits file is not a list")
    index = next(
        (
            at
            for at, entry in enumerate(records)
            if isinstance(entry, Mapping) and str(entry.get(_ADDRESS)) == address
        ),
        None,
    )
    if new is None:
        if index is None:
            raise ApplyError(f"the limits file has no entry for `{address}` to remove")
        return _remove_entry(text, handle, data, records, index)
    row = thaw(new)
    if not isinstance(row, dict):
        raise ApplyError(f"the limits entry for `{address}` is not a mapping")
    if str(row.pop(_ADDRESS, address)) != address:
        raise ApplyError(f"the limits entry for `{address}` names another address")
    if index is None:
        entry = CommentedMap({_ADDRESS: address})
        entry.update((name, value) for name, value in row.items() if value is not None)
        anchored_append(records, entry)
    else:
        entry = records[index]
        for name, value in row.items():
            if value is None:
                if name in entry:
                    _remove(entry, name, last=name == next(reversed(entry)))
            elif name not in entry or entry[name] != value:
                _put(entry, name, value)
    return _dump(handle, data)


def _is_trivia(row: str) -> bool:
    """A blank line or a comment line."""
    stripped = row.strip()
    return not stripped or stripped.startswith("#")


def _remove_entry(text: str, handle: Any, data: Any, records: Any, index: int) -> str:
    """``text`` without ``records[index]`` and the comment lines directly above it.

    Cut from the text rather than from the parsed document: ruamel keeps the
    comment above an entry on the entry before it, so a parsed removal would
    keep the removed entry's comment and drop the next one's.
    """
    if len(records) == 1:
        records.clear()
        return _dump(handle, data)
    rows = text.splitlines(keepends=True)
    start = records.lc.item(index)[0]
    column = len(rows[start]) - len(rows[start].lstrip(" "))
    end = start + 1
    while end < len(rows):
        row = rows[end]
        if not _is_trivia(row) and len(row) - len(row.lstrip(" ")) <= column:
            break
        end += 1
    while end - 1 > start and _is_trivia(rows[end - 1]):
        end -= 1
    while start > 0 and rows[start - 1].strip().startswith("#"):
        start -= 1
    return "".join(rows[:start] + rows[end:])
