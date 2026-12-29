"""Every render a build of the deployment makes, computed from the repo.

The derivation behind ``osprey profile renders``. A facility CI that builds and
pushes the web-terminal images reads this list instead of a build's output: it
needs no ``build/``, and it names each image with
:func:`~osprey.deployment.web_terminals.roster.resolve_cards`, the one function
the build and compose name them with, so the images a pipeline pushes and the
images a deploy pulls are one list.

One row per render: the host (the deployment's own profile), then each render
in the catalog the build writes (:func:`~osprey.cli.build_cmd.profile_model_call_view`
over :func:`~osprey.cli.build_profile_deploy.deployment_render_groups`), in
catalog order, then the render of each person with a file in ``users/``
(:func:`~osprey.deployment.web_terminals.render_naming.person_projection`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from osprey_connectors.errors import BuildProfileError

#: The row keys, in the order every row carries them. ``--json`` is a contract
#: for facility CI, so a key is added here, never renamed or reordered.
RENDER_FIELDS: tuple[str, ...] = (
    "name",
    "kind",
    "tier",
    "cards",
    "project",
    "build_context",
    "local_image",
    "registry_image",
)

#: What a row's ``kind`` says: the deployment's own render, a tier's base group,
#: a group derived from a tier for the cards whose applications differ, a
#: shared login's render, and the render of one person's ``users/`` file.
KIND_HOST = "host"
KIND_BASE = "base"
KIND_DERIVED = "derived"
KIND_SHARED = "shared"
KIND_PERSON = "person"

#: The column headings of the text table, one per field.
_HEADINGS = (
    "NAME",
    "KIND",
    "TIER",
    "CARDS",
    "PROJECT",
    "BUILD CONTEXT",
    "LOCAL IMAGE",
    "REGISTRY IMAGE",
)

#: The roster name a card-less render is resolved under. Never a card: it only
#: lets :func:`resolve_cards` name the render's image the way it names every other.
_PIN_NAME = "render-pin"


def render_rows(repo_root: Path) -> list[dict[str, Any]]:
    """The renders a build of *repo_root* makes, one row each.

    Args:
        repo_root: The deployment root, the directory holding ``profile.yml``.

    Returns:
        The host row first, then one row per catalog render and one per
        person render; each row carries :data:`RENDER_FIELDS` in that order.

    Raises:
        BuildProfileError: A profile does not resolve, a line or group is
            refused, an image cannot be named, or ``image_tag`` references an
            environment variable that is not set.
    """
    from osprey.deployment.compose_generator import resolve_image_defaults
    from osprey.deployment.web_terminals.render_naming import (
        RENDER_KIND_GROUP,
        RENDER_KIND_PERSON,
        RENDER_KIND_SHARED,
        person_projection,
    )
    from osprey.deployment.web_terminals.roster import image_tag_problem, shared_app_name
    from osprey_connectors.workspace import BUILD_DIR_NAME

    from .build_cmd import profile_model_call_view
    from .build_profile import resolve_build_profile
    from .build_profile_deploy import deployment_render_groups
    from .repo_resolver import PROFILE_FILENAME

    resolved, _profile_dir = resolve_build_profile(repo_root / PROFILE_FILENAME, None)
    view = profile_model_call_view(resolved, repo_root, groups=deployment_render_groups(repo_root))

    try:
        host_image = resolve_image_defaults(view)["worker"]
    except ValueError as e:
        raise BuildProfileError(str(e)) from e
    rows = [
        _row(
            name=resolved.project_name,
            kind=KIND_HOST,
            tier=None,
            cards=[],
            project=resolved.project_name,
            build_context=BUILD_DIR_NAME,
            local_image=host_image,
            registry_image=host_image,
        )
    ]

    modules = view.get("modules")
    web_terminals = modules.get("web_terminals") if isinstance(modules, Mapping) else None
    if not isinstance(web_terminals, Mapping) or not web_terminals.get("enabled", True):
        return rows
    catalog = web_terminals.get("renders")
    if not isinstance(catalog, Mapping) or not catalog:
        return rows
    # The view lists no person render; the build writes them beside the
    # groups', after them.
    persons = person_projection(repo_root, resolved.project_name or "", web_terminals)
    persons = {name: entry for name, entry in persons.items() if name not in catalog}
    group_view = web_terminals
    catalog = {**catalog, **persons}
    web_terminals = {**web_terminals, "renders": catalog}

    registry = view.get("registry")
    registry_cfg = dict(registry) if isinstance(registry, Mapping) else {}
    problem = image_tag_problem({**web_terminals, "image_source": "registry"})
    if problem is not None:
        raise BuildProfileError(problem)

    def images(source: str) -> dict[str, str]:
        # A card with a person file runs that person's render, so its group is
        # named from the view without the person renders: a group whose every
        # card has one is still built, under the name it would have without.
        named = _render_images(web_terminals, registry_cfg, source, resolved.project_name)
        if persons:
            named.update(_render_images(group_view, registry_cfg, source, resolved.project_name))
        return named

    local = images("local")
    pushed = images("registry")
    shared_raw = web_terminals.get("shared")
    # An entry is the login's name or a mapping carrying it under ``name``.
    shared = {
        name
        for name in map(shared_app_name, shared_raw if isinstance(shared_raw, list) else [])
        if name is not None
    }

    for name, entry in catalog.items():
        if not isinstance(entry, Mapping):
            continue
        catalog_kind = entry.get("kind")
        if catalog_kind == RENDER_KIND_PERSON:
            kind = KIND_PERSON
        elif catalog_kind == RENDER_KIND_GROUP:
            kind = KIND_DERIVED
        elif catalog_kind == RENDER_KIND_SHARED or name in shared:
            kind = KIND_SHARED
        else:
            kind = KIND_BASE
        # A person's render is run by that person's card alone.
        cards = [name] if kind == KIND_PERSON else entry.get("cards")
        rows.append(
            _row(
                name=name,
                kind=kind,
                tier=entry.get("tier") or name,
                cards=list(cards) if isinstance(cards, list) else [],
                project=entry.get("project"),
                build_context=entry.get("project_path"),
                local_image=local.get(name)
                or _pinned_image(web_terminals, registry_cfg, "local", name),
                registry_image=pushed.get(name)
                or _pinned_image(web_terminals, registry_cfg, "registry", name),
            )
        )
    return rows


def _row(**fields: Any) -> dict[str, Any]:
    return {key: fields[key] for key in RENDER_FIELDS}


def _render_images(
    web_terminals: Mapping[str, Any],
    registry_cfg: dict[str, Any],
    source: str,
    project_name: str | None,
) -> dict[str, str]:
    """Render name → the image :func:`resolve_cards` gives its cards under *source*."""
    from osprey.deployment.web_terminals.roster import resolve_cards

    try:
        cards = resolve_cards(
            {**web_terminals, "image_source": source},
            registry_cfg,
            project_name=project_name,
        )
    except ValueError as e:
        raise BuildProfileError(str(e)) from e
    images: dict[str, str] = {}
    for card in cards:
        # A card with a person file runs its own render, not its group's.
        render, image = card.get("own_render") or card.get("render"), card.get("image")
        if isinstance(render, str) and isinstance(image, str):
            images.setdefault(render, image)
    return images


def _pinned_image(
    web_terminals: Mapping[str, Any],
    registry_cfg: dict[str, Any],
    source: str,
    render: str,
) -> str | None:
    """The image a card on *render* would run, for a render no card runs.

    A tier's base group with no card on it is still built. It resolves as a
    one-card roster pinned to it, with no shared logins, so its image is named
    by :func:`resolve_cards` exactly as a card later given the tier would pull.
    """
    from osprey.deployment.web_terminals.roster import resolve_cards

    pinned = {
        **web_terminals,
        "image_source": source,
        "users": [{"name": _PIN_NAME, "index": 0, "tier": render}],
    }
    pinned.pop("shared", None)
    pinned.pop("authorization", None)
    try:
        (card,) = resolve_cards(pinned, registry_cfg)
    except ValueError as e:
        raise BuildProfileError(str(e)) from e
    image = card.get("image")
    return image if isinstance(image, str) else None


def format_render_rows(rows: list[dict[str, Any]]) -> list[str]:
    """The rows as a text table: a heading line, then one line per render."""
    cells = [list(_HEADINGS)]
    cells.extend(
        [
            row["name"],
            row["kind"],
            row["tier"] or "-",
            ",".join(row["cards"]) or "-",
            row["project"] or "-",
            row["build_context"] or "-",
            row["local_image"] or "-",
            row["registry_image"] or "-",
        ]
        for row in rows
    )
    widths = [max(len(line[i]) for line in cells) for i in range(len(_HEADINGS))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in cells
    ]
