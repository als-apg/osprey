"""Shared-splitter contract: one divider implementation, every resizable pane.

The OKF knowledge panel, the PLAN panel,
ARIEL's rail/list/reader screen, and the
settings drawer all put a draggable divider between two panes. Hand-copying that implementation per host lets the
copies drift — a grip pill as a child element in one and a ``::after`` in
another, disagreeing hover treatments, keyboard and ARIA support in only some
— because nothing fails when a copy stops matching. This is that missing
failure.

The event dashboard is not a host: it is built from discrete views and has no
resizable pane to divide, so it is not listed here.

The contract is static and deliberately shallow: each host's markup must carry
the shared ``.osprey-splitter`` class on a proper ARIA separator, each host's
script must drive it from the design system's ``splitter.js``, and no host may
re-declare the shared visual. Behaviour itself is covered once, in
``tests/interfaces/design_system/splitter.test.mjs``.

Two rules here exist because of specific bugs this suite is meant to prevent:

- **Every** splitter tag is checked, not just the first. ARIEL ships two
  handles, and a first-match-only assertion would leave
  whichever one happened to be second entirely unguarded.
- ``aria-orientation`` is checked against a per-host expected set rather than
  hardcoded to ``vertical``. ``splitter.js`` sets the attribute at runtime from
  its ``axis`` option, but a static guard can only see markup — so hosts
  declare it too, which also means the separator is correctly labelled before
  the module loads.
"""

import re
from pathlib import Path
from typing import NamedTuple

import pytest

REPO = Path(__file__).resolve().parents[2]
INTERFACES = REPO / "src" / "osprey" / "interfaces"

DESIGN_SYSTEM_CSS = INTERFACES / "design_system" / "static" / "css" / "base.css"


class Host(NamedTuple):
    """One resizable-pane surface and where its three halves live."""

    label: str
    #: Markup carrying the ``.osprey-splitter`` element(s), relative to the repo root.
    html: str
    #: Script calling ``initSplitter``, relative to the repo root.
    js: str
    #: Every ``aria-orientation`` value this host is allowed to declare.
    orientations: frozenset[str]
    #: Stylesheets that must not restate the shared visual, relative to the repo root.
    styles: tuple[str, ...]


_IFACE = "src/osprey/interfaces"

#: Every resizable-pane surface in the product.
SPLITTER_HOSTS = [
    Host(
        label="okf",
        html=f"{_IFACE}/okf_panel/static/index.html",
        js=f"{_IFACE}/okf_panel/static/js/contents.js",
        orientations=frozenset({"vertical"}),
        styles=(f"{_IFACE}/okf_panel/static/style.css",),
    ),
    Host(
        label="bluesky-plans",
        html=f"{_IFACE}/bluesky_web/panels/bluesky/index.html",
        js=f"{_IFACE}/bluesky_web/panels/bluesky/plans-view.js",
        orientations=frozenset({"vertical"}),
        styles=(f"{_IFACE}/bluesky_web/panels/bluesky/panel.css",),
    ),
    Host(
        label="ariel",
        html=f"{_IFACE}/ariel/static/index.html",
        js=f"{_IFACE}/ariel/static/js/layout.js",
        # Two handles, both between side-by-side panes: rail|list, list|reader.
        orientations=frozenset({"vertical"}),
        styles=(f"{_IFACE}/ariel/static/css/layout.css",),
    ),
    Host(
        label="drawer",
        html=f"{_IFACE}/web_terminal/static/index.html",
        js=f"{_IFACE}/design_system/static/js/components/osprey-drawer.js",
        orientations=frozenset({"vertical"}),
        styles=(f"{_IFACE}/web_terminal/static/css/drawer.css",),
    ),
]

#: Declarations that define the shared grip-pill look. A host restating any of
#: these is re-forking the visual, which is exactly the drift this guards.
FORKED_VISUAL_PROPERTIES = ("cursor: col-resize", "cursor: row-resize", "touch-action: none")

#: Identifiers from the hand-rolled implementations this feature replaced. Any
#: of them reappearing means a surface has grown a private splitter again.
RETIRED_IMPLEMENTATIONS = (
    "wireVerticalDrag",
    "wireResizers",
    "_beginResizeDrag",
    "_teardownResizeDragListeners",
    "vhandle",
    "hhandle",
)


def _markup(path: str) -> str:
    """The file's real markup: whitespace-normalized, HTML comments removed.

    Comments matter here — every one of these dividers is documented in a
    comment that names the shared class, which would otherwise satisfy these
    assertions without any element existing.
    """
    raw = (REPO / path).read_text(encoding="utf-8")
    return " ".join(re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL).split())


@pytest.mark.parametrize("host", SPLITTER_HOSTS, ids=lambda h: h.label)
def test_splitter_markup_uses_the_shared_class(host: Host) -> None:
    assert "osprey-splitter" in _markup(host.html), (
        f"{host.label}: the pane divider must carry the shared .osprey-splitter class "
        "(design_system/static/css/base.css), not a private copy of the grip pill"
    )


@pytest.mark.parametrize("host", SPLITTER_HOSTS, ids=lambda h: h.label)
def test_every_splitter_is_a_keyboard_reachable_aria_separator(host: Host) -> None:
    """All of them — a first-match-only check leaves later handles unguarded."""
    html = _markup(host.html)
    tags = re.findall(r"<[^>]*osprey-splitter[^>]*>", html)
    assert tags, f"{host.label}: no element carries .osprey-splitter"

    seen_orientations = set()
    for tag in tags:
        assert 'role="separator"' in tag, (
            f"{host.label}: splitter must be role=separator, got {tag}"
        )
        assert "tabindex=" in tag, (
            f"{host.label}: splitter must be focusable — Arrow-key resize is the only way "
            f"to move this divider without a pointer, got {tag}"
        )
        assert "aria-label=" in tag, f"{host.label}: splitter needs an accessible name, got {tag}"

        orientation = re.search(r'aria-orientation="([^"]+)"', tag)
        assert orientation is not None, f"{host.label}: splitter needs aria-orientation, got {tag}"
        assert orientation.group(1) in host.orientations, (
            f"{host.label}: aria-orientation={orientation.group(1)!r} is not one of "
            f"{sorted(host.orientations)} — the markup and splitter.js's axis option disagree"
        )
        seen_orientations.add(orientation.group(1))

    assert seen_orientations == set(host.orientations), (
        f"{host.label}: declared orientations {sorted(host.orientations)} but the markup only "
        f"ships {sorted(seen_orientations)}"
    )


#: The two design-system modules a host may drive its splitter through: the
#: splitter itself, or the panel sidebar, which wraps it (panel-sidebar.js
#: imports splitter.js and calls initSplitter on the host's behalf).
_SPLITTER_DRIVERS = (
    ("/design-system/js/splitter.js", "initSplitter"),
    ("/design-system/js/panel-sidebar.js", "initPanelSidebar"),
)


@pytest.mark.parametrize("host", SPLITTER_HOSTS, ids=lambda h: h.label)
def test_splitter_behaviour_comes_from_the_design_system(host: Host) -> None:
    js = (REPO / host.js).read_text(encoding="utf-8")

    assert any(module in js and call in js for module, call in _SPLITTER_DRIVERS), (
        f"{host.label}: drag/clamp/persist/keyboard behaviour must come from the shared "
        "splitter.js (initSplitter) or the panel sidebar built on it "
        "(panel-sidebar.js, initPanelSidebar), not a local reimplementation"
    )


@pytest.mark.parametrize("host", SPLITTER_HOSTS, ids=lambda h: h.label)
def test_hosts_do_not_restate_the_shared_visual(host: Host) -> None:
    """A host's own stylesheet must not re-declare the grip-pill properties."""
    for style in host.styles:
        css = (REPO / style).read_text(encoding="utf-8")
        for prop in FORKED_VISUAL_PROPERTIES:
            assert prop not in css, (
                f"{host.label}: {Path(style).name} restates '{prop}', which belongs to "
                ".osprey-splitter in the design system's base.css"
            )


def test_no_hand_rolled_drag_implementation_survives() -> None:
    """The retired implementations must not reappear anywhere in the product."""
    offenders: list[str] = []
    for path in (REPO / "src" / "osprey").rglob("*"):
        if path.suffix not in {".js", ".html", ".css"} or "vendor" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name in RETIRED_IMPLEMENTATIONS:
            if name in text:
                offenders.append(f"{path.relative_to(REPO)}: {name}")

    assert not offenders, (
        "hand-rolled splitter code is back — every divider must go through "
        "design_system/static/js/splitter.js:\n  " + "\n  ".join(offenders)
    )


def test_the_shared_visual_actually_exists() -> None:
    """Guards the other direction: the class every host depends on is real."""
    css = " ".join(DESIGN_SYSTEM_CSS.read_text(encoding="utf-8").split())

    assert ".osprey-splitter {" in css
    for prop in FORKED_VISUAL_PROPERTIES:
        assert prop in css, f"base.css .osprey-splitter is missing '{prop}'"
    # Both geometries, so a y-axis divider is not silently left with a
    # col-resize cursor and an upright pill.
    assert '.osprey-splitter[aria-orientation="horizontal"]' in css
    # The interaction states are the whole point of the shared look.
    assert ".osprey-splitter.dragging" in css
    assert ".osprey-splitter:focus-visible" in css


def test_a_drag_can_never_animate_the_property_it_drives() -> None:
    """The structural fix for the defect that motivated this whole feature.

    A ``transition`` on the property a drag is driving makes the pane trail the
    cursor by the transition duration — the browser eases toward a target the
    pointer has already left. Deleting the offending declarations would fix it
    once; asserting the suppression rule exists makes every future transition
    on a splitter pane harmless by construction, which is the difference
    between a fix and a guarantee.
    """
    css = " ".join(DESIGN_SYSTEM_CSS.read_text(encoding="utf-8").split())

    assert "[data-splitter-dragging] { transition: none !important; }" in css, (
        "base.css must suppress transitions on a pane being dragged; without it a host "
        "that transitions width/height reintroduces the trailing-cursor lag silently"
    )


#: The drawer's own-width contract: the attribute a host sets, and the custom
#: properties its bounds are read from. Behaviour is proven in
#: ``tests/interfaces/design_system/test_osprey_drawer.py``; this pins that the
#: names the component reads are the names the design system documents.
DRAWER_OWN_WIDTH_NAMES = (
    "width-key",
    "--osprey-drawer-width-min",
    "--osprey-drawer-width-max",
    "--osprey-drawer-width-collapsed",
)
_DRAWER_JS = INTERFACES / "design_system" / "static" / "js" / "components" / "osprey-drawer.js"
_DESIGN_MD = INTERFACES / "design_system" / "DESIGN.md"
_REFERENCE_PANEL = INTERFACES / "design_system" / "panels" / "reference" / "index.html"


@pytest.mark.parametrize("name", DRAWER_OWN_WIDTH_NAMES)
def test_drawer_own_width_names_are_read_and_documented(name: str) -> None:
    """Each own-width name is quoted in the component, DESIGN.md §13 and the panel."""
    js = _DRAWER_JS.read_text(encoding="utf-8")
    assert f"'{name}'" in js, f"osprey-drawer.js does not read {name}"
    section = _DESIGN_MD.read_text(encoding="utf-8").split("## 13. Panel components", 1)[1]
    assert f"`{name}" in section, f"DESIGN.md §13 does not document {name}"
    assert name in _REFERENCE_PANEL.read_text(encoding="utf-8"), (
        f"the reference panel does not show {name}"
    )


def test_the_shared_drawer_width_key_stays_the_default() -> None:
    """A drawer without ``width-key`` still shares ``osprey-drawer-width``.

    The key is the one every existing resizable drawer reads; renaming it would
    silently drop every user's remembered width.
    """
    js = _DRAWER_JS.read_text(encoding="utf-8")
    assert "const DRAWER_WIDTH_STORAGE_KEY = 'osprey-drawer-width';" in js
