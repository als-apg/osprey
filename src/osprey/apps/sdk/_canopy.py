"""The calling login's CANOPY drafts, as an application's tool server reads one.

The CANOPY authoring tools write each screen a person is building into the
login's draft store, a directory of the terminal's own agent data. A tool
server runs beside the agent in that terminal, so it reads the store directly;
an application's container never does, and is handed what the tool read.

:func:`read_canopy_draft` is the one reader. It takes a draft id, never a path,
and returns the screen document and the images it names, byte for byte. Nothing
outside the draft store is read: no path leaves it, no symbolic link is
followed, and every file and the whole draft are held to a size.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

# The draft store's layout and the library grammar, restated from
# ``osprey.integrations.canopy`` (its ``library`` and ``push.grammar`` modules),
# whose package import loads the command line; tests hold each name equal to
# the integration's.

#: The panel a login shows when it has CANOPY.
PANEL_ID = "canopy"
#: The draft store, below the terminal's agent data.
PERSONAL_SUBPATH = ("canopy", "drafts")
#: Where a CANOPY store keeps its screens and their images: ``<store>/screens/``,
#: as a library does. A draft id and an image path are both read below it.
SCREENS_DIRNAME = "screens"
#: The suffix of a screen document.
SCREEN_SUFFIX = ".screen.json"
#: The suffixes of an image the viewer serves, compared on the lower-cased name.
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".bmp", ".ico"})
#: The suffixes of an image a library takes from a draft: every one but SVG.
PUSH_IMAGE_SUFFIXES = frozenset(IMAGE_SUFFIXES - {".svg"})
#: A draft id, and one segment of an image's path.
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*")
ASSET_SEGMENT = re.compile(r"[A-Za-z0-9 ._-]+")
#: The caps: one file, the files of one draft, and their bytes together.
MAX_ASSET_BYTES = 5 * 2**20
MAX_FILES = 256
MAX_TOTAL_BYTES = 32 * 2**20

#: The login does not show CANOPY, so it has no draft store.
CANOPY_NOT_SHOWN = "canopy_not_shown"
#: The id is not a draft id: letters, digits, ``_`` and ``-`` in ``/``-joined segments.
BAD_DRAFT_ID = "bad_draft_id"
#: The store holds no draft of that id.
DRAFT_NOT_FOUND = "draft_not_found"
#: The screen document is not a JSON object, or a file of the draft cannot be read.
DRAFT_UNREADABLE = "draft_unreadable"
#: A file, the file count or the whole draft is over its cap.
DRAFT_TOO_LARGE = "draft_too_large"
#: The screen names an image outside the draft store, through a link, or of a refused kind.
IMAGE_REFUSED = "image_refused"

#: Where a screen names another file's location rather than a local image.
_REMOTE_MARKS = ("://", "data:")


class CanopyDraftUnavailable(RuntimeError):
    """A draft could not be read. Nothing of it is returned.

    Stable: part of the application SDK's public surface.

    Attributes:
        reason: The stable code: ``canopy_not_shown``, ``bad_draft_id``,
            ``draft_not_found``, ``draft_unreadable``, ``draft_too_large`` or
            ``image_refused``.
        message: One sentence a tool can hand back to the agent.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True)
class CanopyDraft:
    """One draft of the calling login, as :func:`read_canopy_draft` read it.

    Stable: part of the application SDK's public surface.

    Attributes:
        draft_id: The id asked for.
        path: The screen document's path in the draft store, ``/``-joined.
        screen: The screen document's bytes, unchanged.
        images: Each local image the screen names that the store holds, by its
            path in the draft store, bytes unchanged.
        missing: The local images the screen names that the store does not
            hold, by the same paths.
    """

    draft_id: str
    path: str
    screen: bytes
    images: Mapping[str, bytes] = field(default_factory=lambda: MappingProxyType({}))
    missing: tuple[str, ...] = ()


def _drafts_dir() -> Path:
    """Where the calling login's drafts are, refusing a login that does not show CANOPY."""
    from osprey.profiles.web_panels import panel_spec_enabled
    from osprey_connectors.workspace import load_osprey_config, resolve_shared_data_root

    config = load_osprey_config()
    web = config.get("web") if isinstance(config, Mapping) else None
    panels = web.get("panels") if isinstance(web, Mapping) else None
    spec = panels.get(PANEL_ID) if isinstance(panels, Mapping) else None
    if not panel_spec_enabled(spec):
        raise CanopyDraftUnavailable(
            CANOPY_NOT_SHOWN,
            "this login does not show CANOPY, so it has no drafts to read",
        )
    return resolve_shared_data_root(config).joinpath(*PERSONAL_SUBPATH, SCREENS_DIRNAME)


def _read_capped(root: Path, relative: PurePosixPath, cap: int) -> bytes | None:
    """The bytes of ``root/relative``, or ``None`` when no such file exists.

    Every component is opened relative to the one before it and without
    following a link, so the file read is the one the store holds at that
    path. A directory, a link or a special file where a file should be is
    refused, as is a file over *cap*.

    Raises:
        CanopyDraftUnavailable: ``draft_unreadable`` or ``draft_too_large``.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    held: list[int] = []
    try:
        try:
            current = os.open(root, flags | os.O_DIRECTORY)
        except FileNotFoundError:
            return None
        held.append(current)
        for part in relative.parts[:-1]:
            try:
                current = os.open(part, flags | os.O_DIRECTORY, dir_fd=current)
            except FileNotFoundError:
                return None
            held.append(current)
        try:
            leaf = os.open(relative.name, flags | getattr(os, "O_NONBLOCK", 0), dir_fd=current)
        except FileNotFoundError:
            return None
        held.append(leaf)
        if not stat.S_ISREG(os.fstat(leaf).st_mode):
            raise CanopyDraftUnavailable(DRAFT_UNREADABLE, f"{relative} is not a regular file")
        data = bytearray()
        while len(data) <= cap:
            chunk = os.read(leaf, min(1 << 20, cap + 1 - len(data)))
            if not chunk:
                break
            data += chunk
        if len(data) > cap:
            raise CanopyDraftUnavailable(DRAFT_TOO_LARGE, f"{relative} is over {cap} bytes")
        return bytes(data)
    except CanopyDraftUnavailable:
        raise
    except OSError as exc:
        # ELOOP (a link), ENOTDIR (a file where a directory should be), EACCES.
        raise CanopyDraftUnavailable(
            DRAFT_UNREADABLE, f"{relative} cannot be read from the draft store"
        ) from exc
    finally:
        for fd in reversed(held):
            os.close(fd)


def _strings(doc: Any) -> Iterator[str]:
    """Every string value in the JSON document *doc*, in document order."""
    stack = [doc]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, dict):
            stack.extend(reversed(list(node.values())))
        elif isinstance(node, list):
            stack.extend(reversed(node))


def _image_path(screen_dir: PurePosixPath, value: str) -> str | None:
    """The store path of the local image the string *value* names, or ``None``.

    A local image is a relative path with an image suffix; a URL, an absolute
    path and any other string name none. The path is taken relative to the
    screen's own folder, as the viewer takes it.

    Raises:
        CanopyDraftUnavailable: ``image_refused`` for a path that leaves the
            draft store, a segment the library grammar refuses, or a kind of
            image a library does not take.
    """
    suffix = os.path.splitext(value.lower())[1]
    if suffix not in IMAGE_SUFFIXES:
        return None
    if value.startswith("/") or any(mark in value for mark in _REMOTE_MARKS):
        return None
    parts = list(screen_dir.parts)
    for segment in value.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if not parts:
                raise CanopyDraftUnavailable(
                    IMAGE_REFUSED, f"the screen names {value!r}, which is outside the draft store"
                )
            parts.pop()
            continue
        if not ASSET_SEGMENT.fullmatch(segment) or segment.startswith("."):
            raise CanopyDraftUnavailable(
                IMAGE_REFUSED, f"the screen names {value!r}, which is not a path a library holds"
            )
        parts.append(segment)
    if suffix not in PUSH_IMAGE_SUFFIXES:
        raise CanopyDraftUnavailable(
            IMAGE_REFUSED, f"the screen names {value!r}; a {suffix} image is not carried"
        )
    return "/".join(parts)


def read_canopy_draft(draft_id: str) -> CanopyDraft:
    """Read one CANOPY draft of the calling login: its screen and the images it names.

    For an application's tool server, which runs beside the agent in the
    login's terminal. The draft is named by its id, the one the CANOPY
    authoring tools return; ``<id>.screen.json`` in the login's draft store is
    its screen document. Every string in the document that is a relative path
    with an image suffix names a local image, taken relative to the screen's
    folder. Bytes are returned as stored.

    Nothing outside the draft store is read: an image path that leaves it is
    refused, and so is any symbolic link on the way to a file. The screen and
    each image are held to 5 MiB, a draft to 256 files and 32 MiB.

    Stable: part of the application SDK's public surface.

    Args:
        draft_id: The draft's id, such as ``vacuum/overview``.

    Returns:
        The draft.

    Raises:
        CanopyDraftUnavailable: The login does not show CANOPY, the id is not a
            draft id, the store holds no such draft, or the draft breaks one of
            the bounds above. ``reason`` says which.
    """
    if not isinstance(draft_id, str) or not ID_PATTERN.fullmatch(draft_id):
        raise CanopyDraftUnavailable(
            BAD_DRAFT_ID,
            "a draft id is letters, digits, '_' and '-' in '/'-joined segments",
        )
    root = _drafts_dir()
    relative = PurePosixPath(draft_id + SCREEN_SUFFIX)
    screen = _read_capped(root, relative, MAX_ASSET_BYTES)
    if screen is None:
        raise CanopyDraftUnavailable(DRAFT_NOT_FOUND, f"this login has no draft {draft_id!r}")
    try:
        document = json.loads(screen)
    except (ValueError, RecursionError) as exc:
        raise CanopyDraftUnavailable(
            DRAFT_UNREADABLE, f"draft {draft_id!r} is not a JSON document"
        ) from exc
    if not isinstance(document, dict):
        raise CanopyDraftUnavailable(DRAFT_UNREADABLE, f"draft {draft_id!r} is not a JSON object")

    named: dict[str, None] = {}
    for value in _strings(document):
        path = _image_path(relative.parent, value)
        if path is not None:
            named.setdefault(path)
    if len(named) + 1 > MAX_FILES:
        raise CanopyDraftUnavailable(
            DRAFT_TOO_LARGE, f"draft {draft_id!r} names more than {MAX_FILES - 1} images"
        )
    images: dict[str, bytes] = {}
    missing: list[str] = []
    total = len(screen)
    for path in named:
        data = _read_capped(root, PurePosixPath(path), MAX_ASSET_BYTES)
        if data is None:
            missing.append(path)
            continue
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise CanopyDraftUnavailable(
                DRAFT_TOO_LARGE, f"draft {draft_id!r} is over {MAX_TOTAL_BYTES} bytes"
            )
        images[path] = data
    return CanopyDraft(
        draft_id=draft_id,
        path=relative.as_posix(),
        screen=screen,
        images=MappingProxyType(images),
        missing=tuple(missing),
    )
