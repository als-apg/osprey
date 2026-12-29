"""The ``web_panels`` selection, projected onto a render's ``web.panels`` blocks.

A render's tab strip is read from the rendered ``web.panels.<id>`` mapping and
nothing else (``interfaces/web_terminal/app.py``), while what a profile
*selects* is its ``web_panels:`` list. The two are one fact in two places, and
they only stay one fact if the build carries the selection across: every block
the render ends up with — the template's own ``enabled: true`` for a selected
builtin, a ``config:`` fact about a custom panel's address, a fact a render
inherits for a tab it excluded, a block an injector writes into a deploying
render for a tab only its renders select — is told whether this render shows
it. Facts stay where they are (a render cannot subtract ``config:``, and the
Reach Contract copies addresses from the host's render), so nothing about
inheritance moves; only ``enabled`` does, and it says exactly one thing:
*selected here*.

:func:`panel_selection_overrides` is that projection, keyed by id.
:func:`apply_panel_selection` writes it into the rendered document after the
injectors have written their blocks. It indexes each block by its id rather
than through a dotted key, because an id may carry a dot and a dotted key is
split at every one.
:func:`panel_selection_errors` is the model-time refusal of an authored
``enabled`` that contradicts the selection — the same rule
:func:`osprey.cli.build_profile_reach.reach_override_errors` applies to a pinned
port: a spelling that agrees is the same fact, one that disagrees is refused.
The predicate every reader of a block then shares is
:func:`osprey.profiles.web_panels.panel_spec_enabled`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from osprey.profiles.web_panels import (
    BUILD_PANELS,
    BUILD_PANELS_DIRNAME,
    ROSTER_PANEL_ID,
    UNIVERSAL_PANELS,
    panel_id_refusal,
)

__all__ = [
    "admin_render_panels",
    "apply_panel_selection",
    "panel_id_errors",
    "panel_leaf_spellings",
    "panel_presentation_errors",
    "panel_selection_errors",
    "panel_selection_overrides",
    "panel_spelling_errors",
]


def panel_selection_overrides(
    selected_panels: Iterable[str], rendered_config: Mapping[str, Any]
) -> dict[str, bool]:
    """The ``enabled`` every block the render carries is told, keyed by its id.

    ``True`` for a selected (or universal) panel, ``False`` for any other block
    — whatever wrote it and whatever else it says. Only blocks that exist are
    annotated: a selected panel with no block is the template's or an
    injector's to write (and, for a Reach tab, ``selected_panel_errors``'s to
    refuse), not this function's. The id is the block's key as the render
    wrote it, dots included.

    Args:
        selected_panels: The profile's resolved ``web_panels`` selection.
        rendered_config: The render's ``config.yml``, after the injectors.

    Returns:
        Panel id to ``enabled``, in block order, for :func:`apply_panel_selection`.
    """
    web = rendered_config.get("web") if isinstance(rendered_config, Mapping) else None
    panels = web.get("panels") if isinstance(web, Mapping) else None
    if not isinstance(panels, Mapping):
        return {}
    shown = set(selected_panels) | UNIVERSAL_PANELS
    return {str(pid): str(pid) in shown for pid in panels}


def deploys_live_switches(
    deployment_config: Mapping[str, Any], login_configs: Iterable[Mapping[str, Any]]
) -> bool:
    """Whether a deployment runs the live-switches service.

    A roster (multi-user) deployment in which at least one access level sets
    the admin flag runs it; a single-user deployment never does, whatever its
    own flag says. Decided from the profiles, before any render, with the
    predicate :func:`admin_render_panels` applies to each render afterwards.

    Args:
        deployment_config: The deployment profile's ``config:`` block.
        login_configs: Each access level's resolved ``config:`` block.

    Returns:
        ``True`` exactly when the service and its panel entry are injected.
    """
    from osprey.deployment.web_terminals.artifacts import config_is_settings_admin
    from osprey.deployment.web_terminals.roster import has_web_terminal_roster

    from .build_profile_emit import effective_config_subtree, effective_web_terminals

    web_terminals = effective_web_terminals(deployment_config)
    if not has_web_terminal_roster({"modules": {"web_terminals": web_terminals}}):
        return False
    return any(
        config_is_settings_admin(
            {"web": {"config_panel": effective_config_subtree(config, ("web", "config_panel"))}}
        )
        for config in login_configs
    )


def admin_render_panels(rendered_config: Mapping[str, Any]) -> tuple[str, ...]:
    """The panel entries the build selects for an admin access level's render.

    The change-proposals and live-switches services' door-only entries: no
    profile selects them,
    because whether a render shows it is a fact of the render (the admin flag,
    :func:`osprey.deployment.web_terminals.artifacts.config_is_settings_admin`),
    not of a tab list. Every other render leaves them unselected, so the build
    switches off any such block it carries.

    Args:
        rendered_config: The render's ``config.yml``, after the injectors.

    Returns:
        The ids to add to the selection; empty for a render that is no admin's.
    """
    from osprey.deployment.web_terminals.artifacts import config_is_settings_admin
    from osprey.deployment.web_terminals.roster import (
        CHANGE_PROPOSALS_PANEL_ID,
        LIVE_SWITCHES_PANEL_ID,
    )

    if not config_is_settings_admin(rendered_config):
        return ()
    return (CHANGE_PROPOSALS_PANEL_ID, LIVE_SWITCHES_PANEL_ID)


def apply_panel_selection(config_path: Path, projection: Mapping[str, bool]) -> None:
    """Write each block's ``enabled`` into the rendered ``config.yml``.

    Each block is indexed by its id as one key, so ``beam.viewer`` is told
    under ``web.panels["beam.viewer"]`` and nowhere else. A block that is not a
    mapping, such as ``okf: true``, carries no other fact, so it becomes
    ``{enabled: <shown>}``. The write goes through
    :func:`osprey.utils.config_writer.anchored_put`, the public writer with the
    same trailing-section-comment handling a new dotted key gets.

    Args:
        config_path: The render's ``config.yml``.
        projection: Panel id to ``enabled``, from :func:`panel_selection_overrides`.
    """
    from osprey.utils.config_writer import (
        anchored_put,
        load_config_document,
        save_config_document,
    )

    if not projection:
        return
    document = load_config_document(config_path)
    web = document.get("web") if isinstance(document, Mapping) else None
    panels = web.get("panels") if isinstance(web, Mapping) else None
    if not isinstance(panels, dict):
        return
    for pid, shown in projection.items():
        if pid not in panels:
            continue
        block = panels[pid]
        if isinstance(block, dict):
            anchored_put(block, "enabled", shown)
        else:
            anchored_put(panels, pid, {"enabled": shown})
    save_config_document(config_path, document)


def panel_selection_errors(config: Any, selected_panels: Iterable[str]) -> list[str]:
    """Refuse an authored ``web.panels.<id>.enabled`` that contradicts the selection.

    ``web_panels`` is what shows a tab; an ``enabled`` under ``config:`` that
    says otherwise is two spellings of one fact disagreeing. Every spelling the
    render writes to the leaf is found (dotted, prefix-over-mapping, nested) so
    the refusal can name the line to remove — a spelling missed here would be a
    contradiction the projection silently overwrote.

    Args:
        config: The profile's ``config:`` block, whatever shape it parsed as.
        selected_panels: The profile's resolved ``web_panels`` selection.

    Returns:
        One error per contradicting spelling, naming the fix.
    """
    shown = set(selected_panels) | UNIVERSAL_PANELS
    errors: list[str] = []
    for pid in sorted(_spelled_panel_ids(config)):
        for spelling, value in panel_leaf_spellings(config, pid, "enabled"):
            if value is True and pid not in shown:
                errors.append(
                    f"{spelling}: {value!r} but {pid!r} is not in web_panels — the selection "
                    f"is what shows a tab. Add {pid!r} to web_panels, or drop the line."
                )
            elif value is False and pid in shown:
                errors.append(
                    f"{spelling}: {value!r} but {pid!r} is in web_panels — a selected tab is on. "
                    f"Drop {pid!r} from web_panels, or keep it off-screen with "
                    f"web.panels.{pid}.hidden: true."
                )
    return errors


def panel_leaf_spellings(config: Any, pid: str, leaf: str) -> list[tuple[str, Any]]:
    """Every line of *config* the render writes to ``web.panels[pid][leaf]``.

    The render splits a top-level key at every dot and writes every key below
    it whole. A spelling reaches the leaf when its top-level key splits into a
    prefix of ``web``, ``panels``, *pid*, *leaf* and the mapping under it holds
    the rest one key per step. So a dotted *pid* is reached only through a
    mapping that holds it as one key.

    Args:
        config: The profile's ``config:`` block, whatever shape it parsed as.
        pid: The panel id, as the render keys its block.
        leaf: The key inside the block.

    Returns:
        ``(spelling, value)`` per line found, the spelling joined ``key: key``
        the way :func:`osprey.cli.build_profile_reach.spelled_values` writes it.
    """
    if not isinstance(config, Mapping):
        return []
    path = ["web", "panels", pid, leaf]
    found: list[tuple[str, Any]] = []
    for key, value in config.items():
        head = str(key).split(".")
        if head != path[: len(head)]:
            continue
        written = [str(key)]
        node = value
        for step in path[len(head) :]:
            if not isinstance(node, Mapping) or step not in node:
                break
            written.append(step)
            node = node[step]
        else:
            found.append((": ".join(written), node))
    return found


def panel_spelling_errors(config: Any) -> list[str]:
    """Refuse a ``panels.<…>`` key written inside a ``web:`` mapping.

    Only a top-level ``config:`` key is split at its dots, so such a key renders
    as one key under ``web`` with the dots in its name. The line reads like a
    panel and is invisible afterwards: no tab, no refusal, no trace in the
    terminal.

    Args:
        config: The profile's ``config:`` block, whatever shape it parsed as.

    Returns:
        One error per such key, naming the spellings that do reach a panel.
    """
    web = config.get("web") if isinstance(config, Mapping) else None
    if not isinstance(web, Mapping):
        return []
    return [
        f"web: {key}: renders as a key literally named {str(key)!r} under web, not as a "
        f"panel block, because only a top-level config: key is split at its dots. Write it "
        f"as web.{key}, or nest it under web: panels:."
        for key in web
        if str(key).startswith("panels.")
    ]


def panel_id_errors(config: Any) -> list[str]:
    """Refuse a ``web.panels.<id>`` the terminal could never serve.

    An id is a URL path segment and a header value on every proxied hop, and
    the terminal refuses to start on one outside that class — so a profile
    carrying such an id builds a deployment that cannot run. The refusal is
    worth having here as well as there, because a build is where the id is
    still a line in a file the operator has open, and the verdict is the same
    one: :func:`osprey.profiles.web_panels.panel_id_refusal`, not a second
    charset that could drift from the one the proxy actually spells.

    Every spelling of the mapping is read, so an id reaches this check however
    its block was authored.

    Args:
        config: The profile's ``config:`` block, whatever shape it parsed as.

    Returns:
        One refusal per unservable id, id order.
    """
    return [
        refusal
        for pid in sorted(_spelled_panel_ids(config))
        if (refusal := panel_id_refusal(pid)) is not None
    ]


def panel_presentation_errors(config: Any) -> list[str]:
    """Refuse a ``web.panels.<id>.label`` or ``.icon`` the terminal cannot show.

    Both keys say how a panel presents itself, for a built-in and a declared
    panel alike: ``label`` is its name in the sidebar and on its tile, ``icon``
    the design-system glyph of its sidebar row. A label has to be text, and an
    icon has to be a name ``icons.js`` draws: the browser falls back to the
    panel's own glyph for a name it does not know, so a typo would otherwise
    read as a setting that did nothing.

    Args:
        config: The profile's ``config:`` block, whatever shape it parsed as.

    Returns:
        One error per unusable spelling, id order.
    """
    from osprey.interfaces.design_system.icons import icon_names

    errors: list[str] = []
    for pid in sorted(_spelled_panel_ids(config)):
        for spelling, value in panel_leaf_spellings(config, pid, "label"):
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{spelling}: {value!r} is not a label. Write the panel's name as "
                    "text, or drop the line to keep the panel's own."
                )
        for spelling, value in panel_leaf_spellings(config, pid, "icon"):
            if not isinstance(value, str) or value not in icon_names():
                errors.append(
                    f"{spelling}: {value!r} is not a design-system icon. The names are: "
                    f"{', '.join(sorted(icon_names()))}."
                )
    return errors


def _spelled_panel_ids(config: Any) -> set[str]:
    """Every panel id a ``config:`` block names under ``web.panels``, as the render keys it.

    The render splits a top-level key at every dot, so ``web.panels.<id>.<leaf>``
    names its id in the third segment. A key inside a mapping is written as one
    key, dots included, so each key of a mapping under ``web.panels`` is an id
    taken whole. Only the mapping spellings can carry an id with a dot in it.
    A ``panels.<…>`` key inside a ``web:`` mapping names no panel, and
    :func:`panel_spelling_errors` refuses it.
    """
    ids: set[str] = set()
    if not isinstance(config, Mapping):
        return ids
    for key, value in config.items():
        parts = str(key).split(".")
        if parts[:2] == ["web", "panels"]:
            if len(parts) > 2:
                ids.add(parts[2])
            elif isinstance(value, Mapping):
                ids.update(str(sub) for sub in value)
        elif parts == ["web"] and isinstance(value, Mapping):
            panels = value.get("panels")
            if isinstance(panels, Mapping):
                ids.update(str(leaf) for leaf in panels)
    return ids


def _roster_bundle(repo_root: Path) -> dict[str, str]:
    """The ``roster`` panel's files for the deployment at *repo_root*."""
    from .profile_panels import panel_matrix, panel_matrix_bundle

    return panel_matrix_bundle(panel_matrix(repo_root))


#: What writes each of :data:`~osprey.profiles.web_panels.BUILD_PANELS`: the
#: deployment's directory in, the bundle's files out.
_BUILD_PANEL_WRITERS = {ROSTER_PANEL_ID: _roster_bundle}


def write_build_panels(
    selected_panels: Iterable[str],
    config: Mapping[str, Any],
    repo_root: Path,
    render_dir: Path,
) -> dict[str, Any]:
    """Write the bundle of every build-written panel this render selects.

    A panel in :data:`~osprey.profiles.web_panels.BUILD_PANELS` has no server:
    its page is made here, from the deployment's own files, and lands under
    :data:`~osprey.profiles.web_panels.BUILD_PANELS_DIRNAME` in the render, where
    the web terminal serves it from. A profile that gives the id a
    ``web.panels.<id>.url`` has its own panel under that name, and nothing is
    written for it.

    Args:
        selected_panels: The render's ``web_panels`` selection.
        config: The profile's ``config:`` mapping.
        repo_root: The deployment's directory, the one holding ``profile.yml``.
        render_dir: The render the bundles are written into.

    Returns:
        The config overrides that declare each written panel, dotted keys: its
        label, where the profile wrote none.
    """
    selected = set(selected_panels)
    overrides: dict[str, Any] = {}
    for panel_id, label in BUILD_PANELS.items():
        if panel_id not in selected or panel_leaf_spellings(config, panel_id, "url"):
            continue
        bundle_dir = render_dir / BUILD_PANELS_DIRNAME / panel_id
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for name, content in _BUILD_PANEL_WRITERS[panel_id](repo_root).items():
            (bundle_dir / name).write_text(content, encoding="utf-8")
        if not panel_leaf_spellings(config, panel_id, "label"):
            overrides[f"web.panels.{panel_id}.label"] = label
    return overrides
