"""Static validation of the shipped System Health dashboard bundle.

The web terminal mounts ``src/osprey/interfaces/health/static`` as the
``system-health`` panel, so it must satisfy the same fail-closed panel
contract every other shipped surface does: a schema-valid ``manifest.json``,
an entry HTML that opts into shared design-system theming, and zero raw hex
color literals anywhere in its HTML/CSS/JS (it themes only through
``var(--…)`` tokens).

These mirror the reference-panel integration checks in
``tests/interfaces/design_system/test_panel_validator.py`` against the real
bundle directory rather than a synthetic one — if the bundle ever drifts
(a stray hex literal, a dropped design-system link, a malformed manifest),
the validator catches it here before it can ship.
"""

from __future__ import annotations

from pathlib import Path

import osprey
from osprey.interfaces.design_system.panels.validator import (
    MANIFEST_FILENAME,
    refusing,
    validate_panel,
)

# The bundle ships inside the osprey package; locate it from the package
# root (a filesystem path — no import of the interfaces.health subpackage,
# which the later app tasks add).
_BUNDLE_DIR = Path(osprey.__file__).parent / "interfaces" / "health" / "static"


def test_bundle_directory_is_present() -> None:
    # A missing bundle would make the checks below vacuously pass; a
    # standalone presence assertion keeps that failure loud and specific.
    assert (_BUNDLE_DIR / MANIFEST_FILENAME).is_file()
    assert (_BUNDLE_DIR / "index.html").is_file()
    assert (_BUNDLE_DIR / "dashboard.css").is_file()


def test_bundle_validates_with_no_errors() -> None:
    assert refusing(validate_panel(_BUNDLE_DIR)) == []
