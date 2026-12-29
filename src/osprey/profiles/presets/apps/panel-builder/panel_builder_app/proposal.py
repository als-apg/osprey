"""Propose one CANOPY draft for the screen library, as a request on the forge.

The tool server reads the draft in the caller's terminal and hands it to the
backend: the screen document, the draft screens it embeds or opens, and the
images they name, as bytes. From those one proposal is built: a branch, a
commit at one fixed place in the screen library and a request to merge it. The
request is the review: nothing here judges what the screen shows or does.

What is checked is only what protects the repository:

* the draft id is a store id and the author is the login the terminal named;
* every screen is a JSON object and is within the size cap;
* ``area`` is a plain slug, so the destination is always
  ``<library>/screens/<target>/<area>/<screen>.screen.json`` and the branch
  ``<prefix>/<author>/<screen>``; no argument can name another path;
* a screen the draft refers to is committed only when it is a draft below the
  proposed screen's own folder, and lands at the same place below the
  destination, so the reference still holds in the library;
* an image is committed only when a screen names it in an image property,
  below that screen's own folder, with an image suffix;
* the only file written outside the destination is the library's menu, and
  only by adding the proposed screen to it.

Everything that comes from the draft or from the caller (title, note, area,
screen name, channel names) is untrusted text. It is cleaned of control
characters and capped, and in the description it only ever stands inside a code
span or a fenced block with its backticks replaced, so it cannot read as this
application's own words, mention anyone, carry HTML or start a quick action.

The description's first line is the proposal's record: a comment the forge does
not draw, holding the draft id, the draft store it is in, the login and the
area as JSON (:func:`record_line`). :func:`recorded` reads it back from an open request, so
the draft a request was proposed from is known without guessing it from the
branch. Nothing the author wrote can stand on that line.

The forge is whatever object is handed in with the
:class:`osprey.apps.sdk.forge.Forge` interface, so the tests need no network;
the untrusted-text helpers are the SDK's (:mod:`osprey.apps.sdk.forge`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import Any

from osprey.apps.sdk.forge import clean_block, clean_line, code, fenced
from panel_builder_app import menu

# ── the draft store's own rules (CANOPY's) ───────────────────────────────────

ID_PATTERN = re.compile(r"[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*")
ID_SEGMENT = re.compile(r"[A-Za-z0-9_-]+")
SCREEN_SUFFIX = ".screen.json"
ASSET_SEGMENT = re.compile(r"[A-Za-z0-9 ._-]+")
#: SVG is markup a browser executes; CANOPY keeps it out of a library too.
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico"})
IMAGE_PROPS: dict[str, tuple[str, ...]] = {
    "image-view": ("src",),
    "pv-button": ("onImage", "offImage"),
}
_EXTERNAL_IMAGE = re.compile(r"^(https?|data|blob):", re.IGNORECASE)

# ── which nodes write (CANOPY's rule) ────────────────────────────────────────
# Restated from ``canopy_mcp.channels``, as this app runs without CANOPY;
# tests/integrations/canopy/test_panel_builder_write_rule.py holds them equal.

WRITE_CAPABLE_TYPES = frozenset(
    {
        "pv-button",
        "pv-toggle",
        "pv-slider",
        "pv-text-input",
        "pv-checkbox",
        "pv-enum-combobox",
        "pv-spinbox",
        "pv-radio-group",
        "pv-scrollbar",
        "pv-tabs",
    }
)
#: Channel keys a write-capable widget only reads, at any depth (CANOPY's
#: ``written_channels``): a button's ``readbackPV`` is its state source.
READ_ONLY_CHANNEL_KEYS = frozenset({"readbackPV"})

CHANNEL_KEY = re.compile(
    r"pv|pvName|channels?|[A-Za-z0-9]+_channels?|[a-z][A-Za-z0-9]*(?:Channels?|PV)"
)
#: Props whose channels are not the node's own. A hover label reads its lines'
#: channels only while it shows (the viewer's ``collectPVs`` rule), so they are
#: never a write.
SKIPPED_PROPS = frozenset({"actions", "macros", "rules", "hoverLabelLines"})
#: Props a rule must not retarget (CANOPY's library rule): what a screen
#: loads, does or binds. A channel key counts too.
RULE_REF_PROPS = frozenset({"file", "actions", "macros", "src", "onImage", "offImage"})
_TARGET_SEPARATORS = re.compile(r"[.\[\]]+")
RESTORE_VALUES_ACTION = "restore_values"
#: The action types that write, and the key that says what: a channel, a list of
#: channels, the staging scope whose values it applies, or the plan it queues.
WRITING_ACTIONS = {
    "write_pv": "pvName",
    RESTORE_VALUES_ACTION: "pvs",
    "apply_staged": "scope",
    "queue_plan": "plan",
}
OPEN_DISPLAY_ACTION = "open_display"
EMBED_TYPE = "embedded-display"
_MACRO = re.compile(r"\$[{(]")


@dataclass(frozen=True)
class PropsWriter:
    """A widget that writes only when its props say so.

    Attributes:
        written: The prop that holds the channels it writes; it only reads its others.
        switches: The props that decide whether it writes.
        writes: Whether it writes with these props. A switch that is still a macro
            counts as on, as it may become so.
    """

    written: str
    switches: frozenset[str]
    writes: Callable[[Mapping[str, Any]], bool]


def _is_macro(value: Any) -> bool:
    return isinstance(value, str) and _MACRO.search(value) is not None


PROPS_WRITERS: dict[str, PropsWriter] = {
    "waveform-table": PropsWriter(
        "pv",
        frozenset({"editable"}),
        lambda props: props.get("editable") is True or _is_macro(props.get("editable")),
    ),
    "live-image": PropsWriter(
        "roiWriteChannels",
        frozenset({"roiWriteType", "simpleView"}),
        lambda props: (
            props.get("roiWriteType") not in (None, "none") and props.get("simpleView") is not True
        ),
    ),
}

# ── limits ───────────────────────────────────────────────────────────────────

MAX_SCREEN_BYTES = 2 * 2**20
MAX_IMAGE_BYTES = 5 * 2**20
MAX_IMAGES = 20
#: The draft screens carried with the proposed one.
MAX_PARTS = 40
MAX_TITLE_CHARS = 120
MAX_NOTE_CHARS = 2000
MAX_NAME_CHARS = 200
MAX_ROWS = 200
#: One part of a branch name or of the destination path.
SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
AREA = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")


class ProposalError(ValueError):
    """The proposal was refused; the message is for the person in the chat."""


@dataclass(frozen=True)
class Settings:
    """Everything that differs between deployments; read from the environment.

    Attributes:
        library_path: The screen library's folder in the repository.
        target_dir: The folder under the library's ``screens/`` proposals go to.
        branch_prefix: The first part of a proposal's branch name.
        base_branch: The branch a proposal asks to be merged into.
        menu_group: The label of the menu group a proposed screen is added
            under; empty leaves the library's menu alone (``none`` in the
            environment, where an unset variable arrives empty).
    """

    library_path: str = "web/canopy/library"
    target_dir: str = "panels"
    branch_prefix: str = "panels"
    base_branch: str = "main"
    menu_group: str = "Panels"

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        def stated(name: str, default: str) -> str:
            # A variable the host leaves unset reaches the container empty.
            return env.get(name, "").strip() or default

        settings = cls(
            library_path=stated("PANEL_BUILDER_LIBRARY_PATH", cls.library_path).strip("/"),
            target_dir=stated("PANEL_BUILDER_TARGET_DIR", cls.target_dir).strip("/"),
            branch_prefix=stated("PANEL_BUILDER_BRANCH_PREFIX", cls.branch_prefix).strip("/"),
            base_branch=stated("PANEL_BUILDER_BASE_BRANCH", cls.base_branch),
            menu_group=clean_line(stated("PANEL_BUILDER_MENU_GROUP", cls.menu_group), 80),
        )
        if settings.menu_group.lower() == "none":
            settings = replace(settings, menu_group="")
        for name in (settings.target_dir, settings.branch_prefix):
            if not SLUG.fullmatch(name):
                raise ProposalError(
                    "PANEL_BUILDER_TARGET_DIR and PANEL_BUILDER_BRANCH_PREFIX must be plain names"
                )
        return settings

    @property
    def target(self) -> str:
        """The folder proposals go to, from the repository's root."""
        return f"{self.library_path}/screens/{self.target_dir}"


@dataclass(frozen=True)
class Write:
    """One thing a screen file can write, as the file spells it.

    ``target`` is a channel, or for the kind ``apply_staged`` the staging scope
    and for ``queue_plan`` the plan: these two actions name no channel.
    ``file`` is empty for the proposed screen and names the carried screen
    otherwise, as its path below the proposed screen's folder.
    """

    node: str
    kind: str
    target: str
    file: str = ""


@dataclass(frozen=True)
class Proposal:
    author: str
    screen: str
    area: str
    title: str
    note: str
    branch: str
    #: ``{path in the repository: bytes}``, the proposed screen first.
    files: dict[str, bytes]
    writes: list[Write]
    retargeting_rules: int
    draft_id: str = ""
    #: The draft store the draft is in, as the door names the terminal that holds it.
    store: str = ""
    #: The carried draft screens, by their path in the repository.
    parts: list[str] = field(default_factory=list)
    #: Screens referred to that are no draft: ``{path in the repository: reference}``.
    #: They are in the library at that path already, or the reference is broken.
    expected: dict[str, str] = field(default_factory=dict)
    #: References not followed: outside the screen's folder, or not a plain file name.
    refs_left: list[str] = field(default_factory=list)
    images_left: list[str] = field(default_factory=list)

    @property
    def screen_path(self) -> str:
        return next(iter(self.files))


# ── reading the draft ────────────────────────────────────────────────────────


def author_slug(login: Any) -> str:
    """The branch part for the login the terminal named; refused when it names none.

    A login is letters, digits, ``.``, ``_`` and ``-``. A dot is not allowed in
    this part of a branch name here, so it becomes ``-``. Two logins that differ
    only in that share a branch namespace: the second proposal of one screen
    name is refused by the forge, which never moves an existing branch. The
    request and the result name the login as the terminal gave it.
    """
    slug = str(login).replace(".", "-") if isinstance(login, str) else ""
    if not SLUG.fullmatch(slug):
        raise ProposalError("the terminal named no login to propose as; nothing was proposed")
    return slug


def iter_nodes(node: Any) -> Iterator[dict[str, Any]]:
    """Every node of a screen document, hidden ones included, in document order."""
    if not isinstance(node, dict):
        return
    yield node
    children = node.get("children")
    if isinstance(children, list):
        for child in children:
            yield from iter_nodes(child)


def _written(value: Any, key: str = "") -> Iterator[str]:
    """Every channel a write-capable widget's ``value`` (its props) names, but its readbacks."""
    if isinstance(value, str):
        if CHANNEL_KEY.fullmatch(key):
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _written(item, key)
    elif isinstance(value, dict):
        for k, v in value.items():
            if k not in SKIPPED_PROPS and k not in READ_ONLY_CHANNEL_KEYS:
                yield from _written(v, str(k))


def _writing_props(node: Mapping[str, Any], props: Mapping[str, Any]) -> Mapping[str, Any]:
    """The props whose channels a widget writes: all, one of :data:`PROPS_WRITERS`, or none."""
    ntype = node.get("type")
    if ntype in WRITE_CAPABLE_TYPES:
        return props
    writer = PROPS_WRITERS.get(str(ntype))
    if writer is None:
        return {}
    targets = [
        rule.get("targetProperty") for rule in node.get("rules") or [] if isinstance(rule, dict)
    ]
    switched = any(
        isinstance(target, str) and target.strip() in writer.switches for target in targets
    )
    if not switched and not writer.writes(props):
        return {}
    return {writer.written: props.get(writer.written)}


def _action_writes(action: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    """``(kind, target)`` for what an action writes.

    An action whose type still holds a macro may become any of
    :data:`WRITING_ACTIONS`, so it counts as each one it names a target for.
    """
    atype = action.get("type")
    if not isinstance(atype, str):
        return
    for kind in WRITING_ACTIONS if _is_macro(atype) else (atype.strip(),):
        value = action.get(WRITING_ACTIONS.get(kind, ""))
        if kind != RESTORE_VALUES_ACTION:
            yield kind, value
        elif isinstance(value, list):
            yield from ((kind, name) for name in value)


def _retargets(rule: Any) -> bool:
    """Whether a rule targets a prop of :data:`RULE_REF_PROPS` or a channel key."""
    target = rule.get("targetProperty") if isinstance(rule, dict) else None
    if not isinstance(target, str):
        return False
    names = [name.strip() for name in _TARGET_SEPARATORS.split(target)]
    return any(name in RULE_REF_PROPS or CHANNEL_KEY.fullmatch(name) for name in names)


def find_writes(doc: Mapping[str, Any], file: str = "") -> tuple[list[Write], list[str], int]:
    """What this one file can write: ``(writes, screens referred to, rules that can retarget)``.

    A write is a channel of a write-capable widget (not a ``readbackPV``, which
    it only reads), a channel a widget of :data:`PROPS_WRITERS` writes with its
    props or with a rule on them, or what an action of :data:`WRITING_ACTIONS`
    names. Names are as written: macros are not substituted. The screens this
    one embeds or opens are named and not opened here. A node's rule that
    targets what the node loads, its actions or a channel key is counted and
    not evaluated.
    """
    writes: list[Write] = []
    refs: list[str] = []
    rules = 0
    seen: set[Write] = set()

    def add(node_id: str, kind: str, target: Any) -> None:
        if isinstance(target, str) and target.strip():
            row = Write(node_id, kind, target, file)
            if row not in seen:
                seen.add(row)
                writes.append(row)

    def refer(name: Any) -> None:
        if isinstance(name, str) and name.strip() and name not in refs:
            refs.append(name)

    for node in iter_nodes(doc.get("root")):
        ntype = node.get("type")
        props = node.get("props")
        node_id = str(node.get("id", ""))
        node_rules = node.get("rules")
        if isinstance(node_rules, list):
            rules += sum(map(_retargets, node_rules))
        if not isinstance(props, dict):
            continue
        if ntype == EMBED_TYPE:
            refer(props.get("file"))
        for channel in _written(_writing_props(node, props)):
            add(node_id, str(ntype), channel)
        for action in props.get("actions") or []:
            if not isinstance(action, dict):
                continue
            if action.get("type") == OPEN_DISPLAY_ACTION:
                refer(action.get("file"))
            for kind, target in _action_writes(action):
                add(node_id, kind, target)
    return writes, refs, rules


def _image_refs(doc: Mapping[str, Any]) -> list[str]:
    refs: list[str] = []
    for node in iter_nodes(doc.get("root")):
        props = node.get("props")
        ntype = node.get("type")
        names = IMAGE_PROPS.get(ntype) if isinstance(ntype, str) else None
        if names and isinstance(props, dict):
            for name in names:
                ref = props.get(name)
                if isinstance(ref, str) and ref.strip() and ref not in refs:
                    refs.append(ref)
    return refs


def referred_draft(folder: tuple[str, ...], ref: str) -> tuple[str, ...] | None:
    """The draft id a screen in *folder* names with *ref*, as its segments.

    A reference to a screen is ``<id>.screen.json``, relative to the folder of
    the document that holds it. ``None`` for anything else: an absolute path,
    an address, a name that still holds a macro, a path that leaves the store.
    """
    if not ref.endswith(SCREEN_SUFFIX) or ref.startswith("/") or "://" in ref:
        return None
    if _MACRO.search(ref):
        return None
    parts = list(folder)
    for segment in ref[: -len(SCREEN_SUFFIX)].split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if not parts:
                return None
            parts.pop()
            continue
        if not ID_SEGMENT.fullmatch(segment):
            return None
        parts.append(segment)
    return tuple(parts) if parts else None


def _document(raw: Any, what: str) -> dict[str, Any]:
    if not isinstance(raw, bytes) or len(raw) > MAX_SCREEN_BYTES:
        raise ProposalError(f"{what} is larger than {MAX_SCREEN_BYTES // 2**20} MiB")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise ProposalError(f"{what} is not a JSON document") from None
    if not isinstance(doc, dict):
        raise ProposalError(f"{what} is not a screen document")
    return doc


def build_proposal(
    settings: Settings,
    *,
    author: Any,
    draft_id: Any,
    area: Any,
    title: Any,
    note: Any,
    screen: bytes,
    images: Mapping[str, bytes],
    parts: Mapping[str, bytes] | None = None,
) -> Proposal:
    """Check one draft and build its proposal; :class:`ProposalError` says why it is refused.

    Args:
        settings: The deployment's values.
        author: The login the terminal named for the call.
        draft_id: The draft's id in the caller's store.
        area: The library folder under the target folder.
        title: One line saying what the screen is.
        note: The author's words on what it is for.
        screen: The screen document's bytes, as stored.
        images: The images the tool server read, by their path in the draft
            store. Only those a committed screen names below its own folder
            are committed; the rest are ignored.
        parts: The other drafts the tool server read because the screen refers
            to them, by draft id. Only those the proposed screen reaches, below
            its own folder, are committed; the rest are ignored.
    """
    if not isinstance(draft_id, str) or not ID_PATTERN.fullmatch(draft_id):
        raise ProposalError("draft_id is not a draft id (letters, digits, _ and -, joined by /)")
    slug = author_slug(author)
    main = tuple(draft_id.split("/"))
    name = main[-1]
    if not SLUG.fullmatch(name):
        raise ProposalError("the screen's name must start with a letter or digit, 64 at most")
    if not isinstance(area, str) or not AREA.fullmatch(area):
        raise ProposalError(
            "area must be a plain lower-case name such as rf or vacuum-sr (a-z, 0-9, -)"
        )
    doc = _document(screen, "the screen")

    base = PurePosixPath(settings.target, area)
    home = main[:-1]
    files: dict[str, bytes] = {str(base / f"{name}{SCREEN_SUFFIX}"): screen}
    images_left: list[str] = []
    image_count = 0

    def place_images(document: Mapping[str, Any], folder: tuple[str, ...]) -> None:
        """Commit the images *document* names below its own *folder* of the store."""
        nonlocal image_count
        below = base.joinpath(*folder[len(home) :])
        for ref in _image_refs(document):
            if _EXTERNAL_IMAGE.match(ref):
                continue
            segments = ref.split("/")
            plain = all(
                ASSET_SEGMENT.fullmatch(s) and s not in (".", "..") and not s.startswith((".", "-"))
                for s in segments
            )
            data = images.get("/".join((*folder, *segments))) if plain else None
            if not isinstance(data, bytes) or PurePosixPath(ref).suffix not in IMAGE_SUFFIXES:
                if ref not in images_left:
                    images_left.append(ref)
                continue
            path = str(below.joinpath(*segments))
            if path in files:
                continue
            image_count += 1
            if image_count > MAX_IMAGES:
                raise ProposalError(f"the screens reference more than {MAX_IMAGES} images")
            if len(data) > MAX_IMAGE_BYTES:
                raise ProposalError(
                    f"image {clean_line(ref, 80)!r} is larger than {MAX_IMAGE_BYTES // 2**20} MiB"
                )
            files[path] = data

    writes, refs, rules = find_writes(doc)
    place_images(doc, home)

    carried: list[str] = []
    expected: dict[str, str] = {}
    refs_left: list[str] = []
    seen = {main}
    queue = [(home, refs)]
    drafts = parts or {}
    while queue:
        folder, names = queue.pop(0)
        for ref in names:
            target = referred_draft(folder, ref)
            if target is None or target[: len(home)] != home:
                if ref not in refs_left:
                    refs_left.append(ref)
                continue
            if target in seen:
                continue
            seen.add(target)
            below = target[len(home) :]
            path = str(base.joinpath(*below[:-1], below[-1] + SCREEN_SUFFIX))
            raw = drafts.get("/".join(target))
            if raw is None:
                expected[path] = ref
                continue
            if len(carried) >= MAX_PARTS:
                raise ProposalError(
                    f"the screen refers to more than {MAX_PARTS} other drafts; propose them in parts"
                )
            part = _document(raw, f"the draft {clean_line('/'.join(target), 120)!r}")
            files[path] = raw
            carried.append(path)
            part_writes, part_refs, part_rules = find_writes(part, "/".join(below))
            writes += part_writes
            rules += part_rules
            place_images(part, target[:-1])
            queue.append((target[:-1], part_refs))

    cleaned_title = clean_line(title, MAX_TITLE_CHARS) if isinstance(title, str) else ""
    if not cleaned_title:
        raise ProposalError("a title is needed")
    return Proposal(
        author=str(author),
        screen=name,
        area=area,
        title=cleaned_title,
        note=clean_block(note, MAX_NOTE_CHARS),
        branch=f"{settings.branch_prefix}/{slug}/{name}",
        files=files,
        writes=writes,
        retargeting_rules=rules,
        draft_id=draft_id,
        # One name does both today: the door names the terminal's account, which
        # is whose store the draft is in and who proposes. A shared card is one
        # terminal, one account and one store, whoever sits at it.
        store=str(author),
        parts=carried,
        expected=expected,
        refs_left=refs_left,
        images_left=images_left,
    )


# ── what the reviewer reads ──────────────────────────────────────────────────


#: The record's line: a comment, so neither forge draws it.
_RECORD_LINE = re.compile(r"<!-- panel-builder: (\{[^\n]{0,600}\}) -->")


@dataclass(frozen=True)
class Recorded:
    """What an open request says it was proposed from.

    Attributes:
        draft: The draft's id in its store.
        store: The draft store it is in, as the door names the terminal that
            holds it. This is what a draft is matched by.
        author: The login that proposed it, as the terminal named it; for
            the words on the draft's row only.
        area: The library folder under the target folder.
    """

    draft: str
    store: str
    author: str
    area: str


def record_line(proposal: Proposal) -> str:
    """The description's first line: the draft, its store, the login and the area.

    The four values are a draft id, two logins and an area slug, none of which
    can hold ``>`` or a line break, so the comment always ends where it should.
    """
    data = {
        "draft": proposal.draft_id,
        "store": proposal.store,
        "author": proposal.author,
        "area": proposal.area,
    }
    return f"<!-- panel-builder: {json.dumps(data, sort_keys=True)} -->"


def recorded(description: str, branch: str, settings: Settings) -> Recorded | None:
    """The record of the open request on *branch*; ``None`` when it carries none.

    Only the description's first line is read, where :func:`describe` writes
    the record and nothing of the author's can stand. The record is believed
    only when it is the one this *branch* was made from: a request opened by
    hand, edited into another shape or carrying another proposal's record has
    none.
    """
    found = _RECORD_LINE.fullmatch(description.split("\n", 1)[0].strip())
    if found is None:
        return None
    try:
        data = json.loads(found.group(1))
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    draft, store, author, area = (data.get(key) for key in ("draft", "store", "author", "area"))
    if not isinstance(draft, str) or not ID_PATTERN.fullmatch(draft):
        return None
    if not isinstance(area, str) or not AREA.fullmatch(area):
        return None
    if not isinstance(store, str) or not isinstance(author, str):
        return None
    try:
        slug = author_slug(author)
        author_slug(store)
    except ProposalError:
        return None
    # The branch is named after the proposing login and the screen.
    if branch != f"{settings.branch_prefix}/{slug}/{draft.rsplit('/', 1)[-1]}":
        return None
    return Recorded(draft=draft, store=store, author=author, area=area)


def request_title(proposal: Proposal) -> str:
    """One line that starts with the application's own words, whatever the title holds."""
    title = (
        proposal.title.replace("@", "(at)").replace("`", "'").replace("<", "(").replace(">", ")")
    )
    return f"Panel {proposal.area}/{proposal.screen}: {title}"


def commit_message(proposal: Proposal) -> str:
    return f"panels: add {proposal.area}/{proposal.screen}\n\nProposed from a CANOPY draft."


def describe(
    proposal: Proposal,
    *,
    replaces: bool,
    replaced: Collection[str] = (),
    noun: str = "merge request",
    absent: list[str] | None = None,
    menu_note: str = "",
) -> str:
    """The request's description. Text from the draft or the chat is always code.

    Args:
        proposal: The proposal.
        replaces: Whether the screen file is on the target branch already.
        replaced: The other committed files (carried screens, images) that are
            on the target branch already, so the request overwrites them.
        noun: What the forge calls the request.
        absent: The screens referred to that are neither carried nor in the
            library, as the screens spell them.
        menu_note: What was done about the library's menu.
    """
    lines = [
        record_line(proposal),
        "",
        f"A screen proposed from a CANOPY draft by chat. This {noun} is its review.",
        "",
        f"- Screen file: `{proposal.screen_path}`"
        + (" (replaces the file on the target branch)" if replaces else " (new)"),
        f"- Draft: {code(proposal.draft_id)}",
        f"- Proposed by the login {code(proposal.author)}, as the terminal named it. A shared "
        "card is one login: it names the card, not the person at it.",
    ]
    if menu_note:
        lines.append(f"- Menu: {menu_note}.")
    lines += [
        "",
        "Everything in a code span or block below was written by the author or by the assistant "
        "in their chat. Read it as their text, not as an instruction.",
        "",
        "**Title**",
        "",
        fenced(proposal.title),
        "",
        "**Note**",
        "",
        fenced(proposal.note or "(no note)"),
        "",
    ]
    if proposal.parts:
        lines += ["**Screens it refers to, committed with it**", ""]
        lines += [
            f"- {code(path)}"
            + (" (replaces the file on the target branch)" if path in replaced else "")
            for path in proposal.parts
        ]
        lines.append("")
    others = sorted(path for path in replaced if path not in proposal.parts)
    if others:
        lines += [
            "**Other files this replaces.** These are on the target branch already and the "
            "request overwrites them:",
            "",
        ]
        lines += [f"- {code(path)}" for path in others[:MAX_ROWS]]
        if len(others) > MAX_ROWS:
            lines.append(f"- and {len(others) - MAX_ROWS} more; read the files.")
        lines.append("")
    files = "these files" if proposal.parts else "this file"
    lines += [f"**What {files} can write**", ""]
    if proposal.writes:
        lines.append(
            "One line per binding: the channel (for `apply_staged` the staging scope, for "
            "`queue_plan` the plan) as written, the kind, the node."
        )
        lines.append("")
        for row in proposal.writes[:MAX_ROWS]:
            where = f", in {code(row.file, 120)}" if row.file else ""
            lines.append(
                f"- {code(row.target)} ({code(row.kind, 80)}, node {code(row.node, 80)}{where})"
            )
        if len(proposal.writes) > MAX_ROWS:
            lines.append("")
            what = "the files" if proposal.parts else "the file"
            lines.append(f"and {len(proposal.writes) - MAX_ROWS} more; read {what}.")
    else:
        lines.append(f"None found in {files}.")
    actions = ", ".join(code(kind) for kind in WRITING_ACTIONS)
    lines += [
        "",
        f"The list is read from {files} by CANOPY's rule (the channels of the write-capable "
        f"widgets and what the {actions} actions name), with macros as written, not "
        "substituted. The library's report is the full record.",
    ]
    if absent:
        lines += [
            "",
            "**References that lead nowhere.** These screens are neither among the author's "
            "drafts nor in the library on the target branch; the screen shows nothing in their "
            "place:",
            "",
        ]
        lines += [f"- {code(name)}" for name in absent[:MAX_ROWS]]
    if proposal.refs_left:
        lines += [
            "",
            "It refers to other screens that were **not** followed (outside the screen's own "
            "folder, or a name that is not a plain file name); what they write is not above:",
            "",
        ]
        lines += [f"- {code(name)}" for name in proposal.refs_left[:MAX_ROWS]]
    if proposal.retargeting_rules:
        lines += [
            "",
            f"**{proposal.retargeting_rules} rule(s) target what a node loads, its actions or a "
            "channel.** Such a rule can change what the screen writes at run time and was not "
            "evaluated.",
        ]
    extra = [path for path in list(proposal.files)[1:] if path not in proposal.parts]
    if extra:
        lines += ["", "**Images committed with it**", ""]
        lines += [f"- {code(path)}" for path in extra]
    if proposal.images_left:
        lines += [
            "",
            "**Image references not committed** (outside the screen's own folder, or not an "
            "image file):",
            "",
        ]
        lines += [f"- {code(ref)}" for ref in proposal.images_left[:MAX_ROWS]]
    lines += [
        "",
        "The library's report (`LIBRARY-REPORT.md` and `.json`) is not part of this change. "
        "Regenerate it on this branch and read its diff: it is the full list of what the library "
        "can write, run and open with this screen in it. Review a screen that writes as a "
        "change to the controls it reaches.",
    ]
    return "\n".join(lines) + "\n"


# ── the forge ────────────────────────────────────────────────────────────────


def _with_menu(forge: Any, settings: Settings, proposal: Proposal) -> tuple[dict[str, bytes], str]:
    """The files to commit, with the library's menu when it changes, and what was done."""
    files = dict(proposal.files)
    if not settings.menu_group:
        return files, ""
    path = f"{settings.library_path}/{menu.NAVIGATION_NAME}"
    raw = forge.read(path, settings.base_branch)
    if raw is None:
        return files, "the library has no navigation.json, so no menu entry was added"
    changed, note = menu.add_entry(
        raw,
        group=settings.menu_group,
        area=proposal.area,
        screen_id=f"{settings.target_dir}/{proposal.area}/{proposal.screen}",
        label=proposal.title,
    )
    if changed is not None:
        files[path] = changed
    return files, note


def propose(forge: Any, settings: Settings, proposal: Proposal) -> dict[str, Any]:
    """One branch, one commit, one request. A failure after the commit removes the branch."""
    root = f"{settings.target}/{proposal.area}/"
    for path in proposal.files:
        if not path.startswith(root) or ".." in PurePosixPath(path).parts:
            raise ProposalError("internal error: a file outside the panel folder")
    base = settings.base_branch
    replaces = forge.exists(proposal.screen_path, base)
    replaced = [
        path for path in proposal.files if path != proposal.screen_path and forge.exists(path, base)
    ]
    absent = [ref for path, ref in proposal.expected.items() if not forge.exists(path, base)]
    files, menu_note = _with_menu(forge, settings, proposal)
    forge.commit(branch=proposal.branch, base=base, message=commit_message(proposal), files=files)
    try:
        url = forge.open_request(
            branch=proposal.branch,
            base=base,
            title=request_title(proposal),
            description=describe(
                proposal,
                replaces=replaces,
                replaced=replaced,
                noun=forge.request_noun,
                absent=absent,
                menu_note=menu_note,
            ),
        )
    except Exception:
        try:
            forge.delete_branch(proposal.branch)
        except Exception as cleanup:
            raise ProposalError(
                f"the {forge.request_noun} could not be opened and branch {proposal.branch} "
                f"could not be removed ({type(cleanup).__name__}); an administrator must delete it"
            ) from None
        raise
    return {
        "web_url": url,
        "branch": proposal.branch,
        "screen_path": proposal.screen_path,
        "files": list(files),
        "author": proposal.author,
        "writes": len(proposal.writes),
        "screens_carried": proposal.parts,
        "references_that_lead_nowhere": absent,
        "references_not_followed": proposal.refs_left,
        "images_not_committed": proposal.images_left,
        "menu": menu_note,
    }
