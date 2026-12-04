"""``web.panels.canopy.home_screen`` and ``screen_sets`` judged against the project's screens.

The two commands that gate on the profile, ``osprey build`` and
``osprey validate``, call this producer beside the other profile-side checks,
once for the profile and once for each login file. The key names the screen
CANOPY lands on by its library id; a build that rendered an id the library does
not hold would ship a panel that opens on nothing, so it is refused before
anything is written.

The key is inert while the profile does not select the CANOPY panel, and unset
(or empty) it means CANOPY's first screen, so neither case is judged. A value
that references the environment (it contains ``$``) is judged neither way: the
shell that runs the build is not the deployment's ``.env``.

``web.panels.canopy.screen_sets`` declares the screens the host serves from a
directory of its own, each as a folder of the library
(:func:`~osprey.integrations.canopy.library.declared_screen_sets`). The
declaration is judged with the home screen: a folder name the library cannot
hold, or one the committed library holds too, is refused. A home screen below
a set's folder is held to the set's directory where this machine has it. Where
it has none (the set is written on the deploy host, not on a CI runner or a
workstation) the id cannot be judged, and that is a warning
(:func:`repo_screen_set_warnings`), not a refusal: the terminal judges it when
it starts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from osprey.integrations.canopy.library import (
    HOME_SCREEN_KEY,
    SCREEN_SETS_KEY,
    HomeScreen,
    ScreenSet,
    declared_screen_sets,
    find_home_screen,
    screen_set_refusals,
)
from osprey.repo_layout import child_path, entry

CANOPY_PANEL = "canopy"
#: The skills that go with the panel and leave the deployment with it.
CANOPY_SKILLS = ("canopy-panel-builder", "canopy-operator", "canopy-screens")
#: How many of the library's screens a refusal lists.
LISTED_SCREENS = 10


def declared_sets(config: Any) -> Any:
    """What a profile's ``config:`` block writes under ``web.panels.canopy.screen_sets``.

    ``None`` when no spelling of the key is set.
    """
    from .build_profile_model import _MISSING, _config_lookup

    declared = _config_lookup(config, SCREEN_SETS_KEY)
    return None if declared is _MISSING else declared


def _home_screens(
    config: Mapping[str, Any], library_root: Path, screen_sets: tuple[ScreenSet, ...]
) -> list[tuple[str, Any, HomeScreen]]:
    """``(spelling, value, answer)`` for every judged spelling of the home screen key."""
    # Imported in-function: the reach registry behind `spelled_values` pulls
    # the whole service-resolution package in with it.
    from .build_profile_reach import spelled_values

    return [
        (spelling, value, find_home_screen(library_root, value, screen_sets))
        for spelling, value in spelled_values(config, HOME_SCREEN_KEY)
        if value is not None and value != "" and not (isinstance(value, str) and "$" in value)
    ]


def canopy_home_screen_errors(
    config: Mapping[str, Any],
    selected_panels: Iterable[str] | None,
    library_root: Path,
    repo_root: Path | None = None,
) -> list[str]:
    """What a build refuses of the profile's screens: the home screen and the declared sets.

    Args:
        config: The profile's merged ``config:`` block.
        selected_panels: The profile's ``web_panels``, as resolved.
        library_root: The project's screen library,
            ``web/canopy/library`` below the repo root.
        repo_root: The repo a set's relative directory is read against. With
            ``None`` the declared sets are not read and every id is held to
            the library.

    Returns:
        list[str]: One message per fault of ``web.panels.canopy.screen_sets``
        and per set the committed library holds a folder of, then one per
        spelling of ``web.panels.canopy.home_screen`` neither the library nor
        a declared set holds, naming the key as written, the id, the path
        looked in, one fix and up to ten screens the library holds. A home
        screen of a set this machine does not hold is no error.
    """
    if not isinstance(config, Mapping) or CANOPY_PANEL not in (selected_panels or ()):
        return []

    screen_sets: tuple[ScreenSet, ...] = ()
    errors: list[str] = []
    if repo_root is not None:
        screen_sets, faults = declared_screen_sets(declared_sets(config), repo_root, library_root)
        errors += [
            f"The profile's config: block sets `{SCREEN_SETS_KEY}`, but {fault}."
            for fault in faults
        ]
        try:
            shadowed = screen_set_refusals(library_root, screen_sets)
        except OSError:
            shadowed = []  # an unreadable library is the home screen's refusal, below
        errors += [
            f"The profile's config: block sets `{SCREEN_SETS_KEY}`, but the committed "
            f"library holds that folder ({line})."
            for line in shadowed
        ]
    for spelling, value, home in _home_screens(config, library_root, screen_sets):
        if home.problem is None:
            continue
        holdings = "" if home.screen_set is not None else f" {_holdings(home.screens)}"
        errors.append(
            f"The profile's config: block sets `{spelling}` to {value!r}, but {home.problem} "
            f"(looked in {home.looked_in}). {home.fix}{holdings}"
        )
    return errors


def canopy_screen_set_warnings(
    config: Mapping[str, Any], selected_panels: Iterable[str] | None, repo_root: Path
) -> list[str]:
    """One message per declared screen set this machine does not hold.

    The set is the deploy host's, so its absence here refuses nothing; the
    message says what was therefore not judged. Empty while the profile does
    not select the CANOPY panel.
    """
    if not isinstance(config, Mapping) or CANOPY_PANEL not in (selected_panels or ()):
        return []
    library_root = child_path(repo_root / entry("web").path, "web", "canopy-library")
    screen_sets, _faults = declared_screen_sets(declared_sets(config), repo_root, library_root)
    absent = [screen_set for screen_set in screen_sets if not screen_set.present]
    if not absent:
        return []
    from .build_profile_reach import spelled_values

    names = {screen_set.name for screen_set in absent}
    unjudged: dict[str, list[str]] = {}
    for spelling, value in spelled_values(config, HOME_SCREEN_KEY):
        folder, _, below = value.partition("/") if isinstance(value, str) else ("", "", "")
        if below and folder in names:
            unjudged.setdefault(folder, []).append(f"`{spelling}` ({value!r})")
    warnings = []
    for screen_set in absent:
        homes = unjudged.get(screen_set.name)
        left = f" {' and '.join(homes)} is not judged here." if homes else ""
        warnings.append(
            f"`{SCREEN_SETS_KEY}`: {screen_set.absence}.{left} The set is the deploy host's: "
            "a web terminal there serves it and judges the home screen when it starts, and "
            "`osprey up` creates a missing directory empty."
        )
    return warnings


def _holdings(screens: tuple[str, ...]) -> str:
    if not screens:
        return "The library holds no screens."
    shown = ", ".join(repr(screen) for screen in screens[:LISTED_SCREENS])
    more = len(screens) - LISTED_SCREENS
    tail = f", and {more} more" if more > 0 else ""
    return f"The library holds {shown}{tail}."


def repo_home_screen_errors(
    profile: Any, repo_root: Path, overlays: tuple[Path, ...] = ()
) -> list[str]:
    """:func:`canopy_home_screen_errors` for a repo's profile and each of its login files.

    Each layer file (:func:`~osprey.cli.build_cmd._layer_files`) is judged on
    the resolution the build renders it from, with the same overlays, and
    against the library under ``repo_root``'s ``web`` root; its messages are
    headed by the file's path. A layer that does not resolve on its own is not
    judged here: whether it resolves is the build's question, asked where it
    renders the layer, and ``osprey validate`` does not ask it of a repo.

    Args:
        profile: The repo profile's resolved ``BuildProfile``.
        repo_root: The directory holding ``profile.yml``.
        overlays: The host-variant overlays the profile was resolved with.
    """
    from osprey_connectors.errors import BuildProfileError

    from .build_cmd import _layer_files
    from .build_profile import resolve_build_document

    errors = profile_home_screen_errors(profile, repo_root)
    # A layer that inherits the profile's value inherits its refusal too, and
    # the one fix in profile.yml clears both, so it is reported once.
    inherited = set(errors)
    for _kind, layer in _layer_files(repo_root):
        try:
            layer_profile = resolve_build_document(layer, None, overlays).profile
        except BuildProfileError:
            continue
        heading = layer.relative_to(repo_root).as_posix()
        errors.extend(
            f"{heading}: {error}"
            for error in profile_home_screen_errors(layer_profile, repo_root)
            if error not in inherited
        )
    return errors


def repo_screen_set_warnings(
    profile: Any, repo_root: Path, overlays: tuple[Path, ...] = ()
) -> list[str]:
    """:func:`canopy_screen_set_warnings` for a repo's profile and each of its login files.

    Walked as :func:`repo_home_screen_errors` walks them, and a warning a
    login file inherits from the profile is given once.
    """
    from osprey_connectors.errors import BuildProfileError

    from .build_cmd import _layer_files
    from .build_profile import resolve_build_document

    warnings = profile_screen_set_warnings(profile, repo_root)
    inherited = set(warnings)
    for _kind, layer in _layer_files(repo_root):
        try:
            layer_profile = resolve_build_document(layer, None, overlays).profile
        except BuildProfileError:
            continue
        heading = layer.relative_to(repo_root).as_posix()
        for warning in profile_screen_set_warnings(layer_profile, repo_root):
            if warning not in inherited:
                inherited.add(warning)
                warnings.append(f"{heading}: {warning}")
    return warnings


def profile_screen_set_warnings(profile: Any, root: Path) -> list[str]:
    """:func:`canopy_screen_set_warnings` for one resolved profile."""
    return canopy_screen_set_warnings(profile.config, profile.web_panels, root)


def profile_home_screen_errors(profile: Any, root: Path) -> list[str]:
    """:func:`canopy_home_screen_errors` for one resolved profile.

    The library is the web row's canopy library under ``root``.
    """
    return canopy_home_screen_errors(
        profile.config,
        profile.web_panels,
        child_path(root / entry("web").path, "web", "canopy-library"),
        root,
    )


def without_unstaged_panel(profile: Any, repo_root: Path, *, staging_runs: bool = True) -> Any:
    """*profile* without the CANOPY panel when the build stages no payload for it.

    With ``OSPREY_CANOPY_PAYLOAD`` unset, or with no lifecycle step run
    (``staging_runs`` false, ``--skip-lifecycle``), and staging not skipped,
    the image carries no CANOPY, so the panel, its skills and a
    ``default_panel`` naming it leave the render rather than ship broken. Any
    other profile is returned as is.
    """
    from dataclasses import replace

    from osprey.integrations.canopy.stage import panel_off

    if CANOPY_PANEL not in (profile.web_panels or ()) or not panel_off(
        repo_root, staging_runs=staging_runs
    ):
        return profile
    dropped = replace(
        profile,
        web_panels=[panel for panel in profile.web_panels if panel != CANOPY_PANEL],
        default_panel=None if profile.default_panel == CANOPY_PANEL else profile.default_panel,
        skills=[skill for skill in profile.skills if skill not in CANOPY_SKILLS],
    )
    # Not a dataclass field, so `replace` does not carry it.
    dropped.inherited_preset = profile.inherited_preset
    return dropped


def unstaged_panel_error(profile: Any, repo_root: Path, stage_dir: Path) -> str | None:
    """Why a build keeping the CANOPY panel cannot ship it, or ``None`` when it can.

    Run after ``pre_build``: a profile that still serves the panel, with staging
    on, needs the payload the staging step writes into ``stage_dir``. A
    ``pre_build`` that never ran the step (or ran one that staged nothing)
    would otherwise ship a panel with no CANOPY behind it.
    """
    from osprey.integrations.canopy import PAYLOAD_DIRNAME
    from osprey.integrations.canopy.stage import (
        CHECK_ENV,
        PAYLOAD_ENV,
        STAGED_FILENAME,
        staging_skipped,
    )

    if CANOPY_PANEL not in (profile.web_panels or ()):
        return None
    if staging_skipped(repo_root):
        return None
    if (stage_dir / PAYLOAD_DIRNAME / STAGED_FILENAME).is_file():
        return None
    return (
        f"the CANOPY panel is on and {PAYLOAD_ENV} names a payload, but pre_build staged "
        f"none: add the step '\"{{python}}\" -m osprey.integrations.canopy.stage' to "
        f"lifecycle.pre_build, or set {CHECK_ENV}=0 to build without a payload"
    )
