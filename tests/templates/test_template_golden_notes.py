"""Every bundled service template names the suites that pin its render.

Each template under the packaged ``templates/services/`` tree opens with a
Jinja comment saying its render is pinned byte for byte and listing one
regeneration command per suite that pins it. The note exists so an editor
learns what a reworded comment costs *in the file being edited*, rather than
meeting it later as a red full-tree gate.

A note is a copy of a mapping that lives elsewhere, so it can go stale. These
tests derive the same mapping from its sources — the defaults suite's glob and
the axis-shapes suite's ``SCENARIOS`` — and fail when a template names a suite
that does not pin it, or omits one that does.

The same derivation covers the shared partials those templates import. A
partial writes no file of its own, so what it can honestly name is the union of
the suites pinning its importers — the goldens a single macro edit moves, all
at once, and none of them visible from where an importer sits.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

# Imported by bare module name, not as ``tests.templates.…``: this directory
# carries no ``__init__.py``, so pytest puts it on ``sys.path`` and names each
# module by its basename.
from test_render_axis_shapes import SCENARIOS
from test_render_defaults_golden import TEMPLATES, _golden_name, _templates_root

#: The regeneration entry point that pins EVERY bundled template: it discovers
#: them by glob, so a template it does not pin cannot exist.
_DEFAULTS_ENTRY_POINT = "tests/templates/test_render_defaults_golden.py"

#: The entry point that pins whatever some ``Scenario.templates`` names.
_AXIS_SHAPES_ENTRY_POINT = "tests/templates/test_render_axis_shapes.py"

#: The deployment suites that each pin exactly one template, by service key.
#: A literal map rather than a derivation: each of these renders one service on
#: a path of its own, and there is no glob or table to read it back off.
_DEPLOYMENT_SUITES = {
    "tests/deployment/test_lane_compose.py": "bluesky",
    "tests/deployment/test_va_compose_instances.py": "virtual_accelerator",
    "tests/deployment/test_recorder_compose_target.py": "archiver_recorder",
}


#: Templates-root-relative paths of the shared partials the service templates
#: import. Discovered by the same ``_*.j2`` glob the build ships them by
#: (``osprey.cli.build_injectors._SHARED_SERVICE_PARTIALS``), so a partial added
#: later cannot slip in unnoted.
_PARTIALS = sorted(
    path.relative_to(_templates_root()).as_posix()
    for path in _templates_root().glob("services/_*.j2")
)


def _service_key(rel_path: str) -> str:
    """The service a bundled template renders, from its templates-root path.

    The one template at the services root renders no single service; it is
    keyed ``services-root``, the name its golden already carries. A directory's
    further compose template is keyed ``<service>.<role>``, as its golden is:
    the suites that pin a service's own template do not render it.
    """
    return PurePosixPath(_golden_name(rel_path)).stem


def _template_text(rel_path: str) -> str:
    """The source of the bundled template at *rel_path*."""
    return (_templates_root() / rel_path).read_text(encoding="utf-8")


def _scenario_named() -> set[str]:
    """Service keys named by at least one axis-shapes scenario."""
    return {key for scenario in SCENARIOS for key in scenario.templates}


def test_every_template_names_the_defaults_entry_point() -> None:
    """The suite that pins all of them is listed in all of them."""
    missing = [rel for rel in TEMPLATES if _DEFAULTS_ENTRY_POINT not in _template_text(rel)]
    assert not missing, (
        "these templates omit the defaults regeneration command "
        f"({_DEFAULTS_ENTRY_POINT}), which pins every bundled template: "
        f"{sorted(_service_key(rel) for rel in missing)}"
    )


def test_the_axis_shapes_entry_point_is_named_by_exactly_the_scenario_templates() -> None:
    """A template a scenario renders names that suite; one no scenario renders does not."""
    named = _scenario_named()
    omits = sorted(
        _service_key(rel)
        for rel in TEMPLATES
        if _service_key(rel) in named and _AXIS_SHAPES_ENTRY_POINT not in _template_text(rel)
    )
    claims = sorted(
        _service_key(rel)
        for rel in TEMPLATES
        if _service_key(rel) not in named and _AXIS_SHAPES_ENTRY_POINT in _template_text(rel)
    )
    assert not omits, (
        f"these templates are rendered by some Scenario.templates but omit "
        f"{_AXIS_SHAPES_ENTRY_POINT}: {omits}"
    )
    assert not claims, (
        f"these templates name {_AXIS_SHAPES_ENTRY_POINT} but no scenario "
        f"renders them, so that suite pins nothing of theirs: {claims}"
    )


def test_each_deployment_suite_is_named_only_by_the_template_it_pins() -> None:
    """One suite, one template — and no other template claims it."""
    for entry_point, key in _DEPLOYMENT_SUITES.items():
        by_key = {_service_key(rel): rel for rel in TEMPLATES}
        assert key in by_key, f"{entry_point} pins {key}, which is not a bundled template"
        assert entry_point in _template_text(by_key[key]), (
            f"the {key} template omits {entry_point}, the suite that pins its render"
        )
        claims = sorted(
            other
            for other, rel in by_key.items()
            if other != key and entry_point in _template_text(rel)
        )
        assert not claims, f"these templates name {entry_point}, which pins {key} alone: {claims}"


def _importers(partial_rel: str) -> set[str]:
    """Service keys of the bundled templates that import *partial_rel*.

    The import STATEMENT is what counts, not the filename: a header comment
    names sibling partials in prose, and a template's own explainer could too.
    The pattern matches both the project-rooted spelling every bundled template
    uses and the bare-name spelling a differently rooted Environment would.
    """
    basename = PurePosixPath(partial_rel).name
    pattern = re.compile(r'{%-?\s*import\s+"(?:services/)?' + re.escape(basename) + r'"')
    return {_service_key(rel) for rel in TEMPLATES if pattern.search(_template_text(rel))}


def _suites_for(key: str) -> set[str]:
    """The regeneration entry points that pin one service key's render."""
    suites = {_DEFAULTS_ENTRY_POINT}
    if key in _scenario_named():
        suites.add(_AXIS_SHAPES_ENTRY_POINT)
    suites |= {entry for entry, pinned in _DEPLOYMENT_SUITES.items() if pinned == key}
    return suites


def test_each_shared_partial_names_exactly_the_suites_that_pin_its_importers() -> None:
    """A partial's reach is every importer's goldens, so it names every suite."""
    all_entry_points = {_DEFAULTS_ENTRY_POINT, _AXIS_SHAPES_ENTRY_POINT, *_DEPLOYMENT_SUITES}
    for partial in _PARTIALS:
        text = _template_text(partial)
        expected: set[str] = set()
        for key in _importers(partial):
            expected |= _suites_for(key)
        observed = {entry for entry in all_entry_points if entry in text}
        assert observed == expected, (
            f"{partial} omits these suites, which pin an importer of it: "
            f"{sorted(expected - observed)}; and names these, which pin none of "
            f"its importers: {sorted(observed - expected)}"
        )


def test_every_shared_partial_is_imported_by_some_template() -> None:
    """A partial nothing imports — or an import regex that matches nothing —
    would make the test above vacuously true, so fail loudly instead."""
    orphans = sorted(partial for partial in _PARTIALS if not _importers(partial))
    assert not orphans, (
        "no bundled template carries an import of these partials, so nothing "
        f"pins their render and the suites they name are unverifiable: {orphans}"
    )
