"""Each person's own text in a render, and the one the signed-in login reads.

A person's own text, ``agent/context/<user>/extra.md`` in the deployment, is
the instruction piece ``person-<user>``. It is placed in the render the
person's card runs (their own render with a person file, else their access
level's), never composed into ``CLAUDE.md``: logins of one access level share
the render and its image, so the render keeps every such text in a file of its
own and ``CLAUDE.md`` imports one fixed file, a link:

    <render>/CLAUDE.md                      ... @agent/context/person.md
    <render>/agent/context/person.md   ->   nobody.md          (as built)
                                       ->   people/<login>.md  (container start)
    <render>/agent/context/nobody.md        empty
    <render>/agent/context/people/<login>.md

The build points the link at the empty file. A container start, as root before
the privilege drop, re-points it at the file of ``OSPREY_TERMINAL_USER`` when
there is one (:func:`point_person_text`). Any other launch reads nothing. The
agent may not edit the directory (:func:`person_text_deny`); it can still open
the files, so a text holds nothing private.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from osprey.repo_layout import entry

#: The render directory holding everything below; nothing else is written there.
#: The render keeps the people's texts where the deployment keeps them.
PERSON_TEXT_ROOT = PurePosixPath(entry("web-terminal-context").path)
#: Where a render keeps its people's own texts, one ``<login>.md`` each.
PERSON_TEXTS_DIR = PERSON_TEXT_ROOT / "people"
#: The file ``CLAUDE.md`` imports: a link to the signed-in login's own text.
PERSON_TEXT_LINK = PERSON_TEXT_ROOT / "person.md"
#: What the link points at when the login has no text of its own: an empty file.
NO_PERSON_TEXT = PERSON_TEXT_ROOT / "nobody.md"
#: The import line, project-relative, so Claude Code reads it without asking.
PERSON_TEXT_IMPORT = f"@{PERSON_TEXT_LINK}"

#: The owner of a person's own piece: ``person:<login>``.
_PERSON_OWNER = "person:"


def person_login(piece: Any) -> str | None:
    """The login whose own text *piece* is; ``None`` for any other piece."""
    owner = getattr(piece, "owner", "") or ""
    if not owner.startswith(_PERSON_OWNER):
        return None
    return owner.removeprefix(_PERSON_OWNER) or None


def shown_to(owner: str, login: str | None) -> bool:
    """Whether a piece of *owner* is shown to *login*: anyone's but another person's own text.

    People of one access level share a render, which holds each one's own
    text; a login is shown its own only, and a reader with no login none.
    """
    if not owner.startswith(_PERSON_OWNER):
        return True
    return bool(login) and owner.removeprefix(_PERSON_OWNER) == login


def person_texts(pieces: Any) -> dict[str, str]:
    """``{login: text}`` of every person's own piece *pieces* carries, in login order.

    Args:
        pieces: The render's :class:`~osprey.cli.profile_conventions.DeploymentPieces`.
    """
    found: dict[str, str] = {}
    for piece in pieces.extra_pieces:
        login = person_login(piece)
        if login is not None and piece.name in pieces.texts:
            found[login] = pieces.texts[piece.name].text
    return dict(sorted(found.items()))


def person_text_file(render_dir: Path, login: str) -> Path:
    """The file in the render holding *login*'s own text.

    The render's pieces record names the piece but not its text: every login
    of the render reads the record, so the text is read from here, for its
    own login only.
    """
    return render_dir / PERSON_TEXTS_DIR / f"{login}.md"


def claude_md_import(texts: Mapping[str, str]) -> str:
    """The line ``CLAUDE.md`` ends with when the render holds a person's text; else empty."""
    return f"\n{PERSON_TEXT_IMPORT}\n" if texts else ""


def place_person_texts(render_dir: Path, texts: Mapping[str, str]) -> None:
    """Write *texts* into the render, the link pointing at the empty file.

    What an earlier render left there is removed first, so a person who left
    the render leaves no text behind. With no text nothing is written.

    Args:
        render_dir: The render root.
        texts: ``{login: text}`` (:func:`person_texts`).
    """
    root = render_dir / PERSON_TEXT_ROOT
    if root.is_symlink() or root.is_file():
        root.unlink()
    elif root.is_dir():
        shutil.rmtree(root)
    agent = root.parent
    if agent.is_dir() and not any(agent.iterdir()):
        agent.rmdir()
    if not texts:
        return
    people = render_dir / PERSON_TEXTS_DIR
    people.mkdir(parents=True)
    for login, text in texts.items():
        (people / f"{login}.md").write_text(text, encoding="utf-8")
    (render_dir / NO_PERSON_TEXT).write_text("", encoding="utf-8")
    _link(render_dir, NO_PERSON_TEXT)


def point_person_text(render_dir: Path, login: str | None) -> str | None:
    """Point the link at *login*'s own text, else at the empty file.

    Run at container start, after the drift regen and before the privilege
    drop, with the container's ``OSPREY_TERMINAL_USER``.

    Args:
        render_dir: The render root.
        login: The signed-in login; ``None`` or empty for none.

    Returns:
        The login whose text the link now names; ``None`` when it names the
        empty file, or the render holds no person text at all.
    """
    if not (render_dir / PERSON_TEXT_LINK).is_symlink():
        return None
    own = PERSON_TEXTS_DIR / f"{login}.md" if login else None
    if own is not None and _plain_name(login) and (render_dir / own).is_file():
        _link(render_dir, own)
        return login
    _link(render_dir, NO_PERSON_TEXT)
    return None


def person_text_deny() -> list[str]:
    """The file-tool denies on the render's person texts and their link.

    Spelled project-relative and working-directory relative, as
    :func:`~osprey.cli.templates.claude_code.watchdog_deny` spells the render's
    own ``watchdogs/``.
    """
    return [f"Edit(/{PERSON_TEXT_ROOT}/**)", f"Edit({PERSON_TEXT_ROOT}/**)"]


def _plain_name(login: str | None) -> bool:
    """Whether *login* names one file in the people directory, and nothing else."""
    if not login:
        return False
    return "/" not in login and "\\" not in login and not login.startswith(".")


def _link(render_dir: Path, target: PurePosixPath) -> None:
    """Point the link at *target*, relative to the link.

    Both callers run before any session reads the render (the build, and the
    container start ahead of the privilege drop), so the link is removed and
    made again rather than swapped in place.
    """
    link = render_dir / PERSON_TEXT_LINK
    relative = os.path.relpath(target, PERSON_TEXT_LINK.parent)
    link.unlink(missing_ok=True)
    link.symlink_to(relative)
