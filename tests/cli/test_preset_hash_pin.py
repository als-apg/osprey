"""Pin: every bundled preset's and login's content hash.

``preset_hash`` is stamped into ``.osprey-manifest.json`` at build time, and
each login's digest into the provenance header of the file ``osprey
init`` materializes from it; the drift and preset-update checks compare both,
so a hash that moves reports drift on every already-deployed project. The
digests below are deliberately hardcoded rather than recomputed — a test that
derives its expectation from the code under test would pin nothing.

Any change to these values means a preset's *resolved content*, or a login's
document, changed. That is a legitimate thing to do, but it is a
deploy-visible event: update the digest here in the same commit, knowingly.
"""

from __future__ import annotations

from pathlib import Path

from osprey.cli.build_profile import list_presets
from osprey.cli.build_profile_merge import _hash_resolved_profile, compute_preset_hash
from osprey.cli.build_profile_presets import list_tiers
from osprey.cli.build_profile_updates import app_tree_digest
from osprey.profiles import presets

PRESET_APPS_DIR = Path(presets.__file__).parent / "apps"


def _bundled_names() -> list[str]:
    """Every bundled root preset, then every login as ``tiers/<stem>``."""
    return list_presets() + [f"tiers/{name}" for name in list_tiers()]


# preset or login name -> content hash. A root preset hashes its resolved
# profile; a login hashes its own document, since that document is what
# ``osprey init`` copies into a deployment.
PINNED_PRESET_HASHES: dict[str, str] = {
    # A digest moves whenever its preset's resolved content does, and the commit
    # that moves it says why. A comment is not resolved content, and neither is
    # a key the hash pops before digesting, so editing either moves nothing.
    "demo": ("sha256:f69b3674849e2e8a5b0b52c7b5d64e9dd88c16dda853e5d1d6e8d7c6ea4ea8b3"),
    "hello-world": ("sha256:0a4c3a2f80c2a202fef4c2229ffaa67be304bc684726047b4c660ec7f088f064"),
    "tiers/admin": ("sha256:7a009940d0ae68c4c5861ec25cce491982376ae5cadf9fc8917739a456a9eddd"),
    "tiers/readonly": ("sha256:8d24dbff3b01876824e3fc10ac61595d9e841feddf632064894ceef7e5031a81"),
    "tiers/readwrite": ("sha256:b9d4b4bbc15d569649062636055ae0a9997948679b7ec84228991e287b7df2a3"),
    "tiers/channel-finder": (
        "sha256:b61862fa071d48b103689c307dcb48403648e7b10a490387c6f1e935aab75d52"
    ),
    "tiers/knowledge": ("sha256:909972ecd11bfe99ae18a729cca7f9723085eb7ba10c64c3fb9a4f9548e5fb25"),
    "tiers/logbook": ("sha256:4eaa7c73e6a0df332800ab8f0d395982afd3e67288e157bb79ab25e5c8061226"),
}


# application name -> the digest ``osprey init`` records for its copy in the
# application's ``.provenance``. An application is deploy-visible source as a
# preset is: moving its digest reports every copy in a deployment as drifted.
PINNED_APP_TREE_DIGESTS: dict[str, str] = {
    "lattice": ("sha256:5f286571b1cef035bc2e0b66e75cf5f254c961cdd30cf5bee350c76983c71928"),
    "machine-state": ("sha256:575a1f64b4affc5f5c586743fd5f7548b322436a03f513ff871ccd62ac1d0810"),
    "panel-builder": ("sha256:aafc56cf1285389ac9d5d7f49089a9a2120dc0f5ac2a26e082d8b82d241336c4"),
}


def test_bundled_preset_set_is_pinned():
    """A new preset or login must be classified here before it ships.

    Without this the digest comparison below would silently skip an unpinned
    one, and the pin would degrade as presets and logins are added.
    """
    assert sorted(_bundled_names()) == sorted(PINNED_PRESET_HASHES)


def test_every_bundled_preset_hash_is_unchanged():
    """Every preset and login hashes to its pinned digest.

    This is what gives the values above their meaning: without it the dict is
    dead data, and a preset's resolved content could move — a deploy-visible
    event every already-deployed project reads as stale — with nothing saying
    so.
    """
    actual = {name: compute_preset_hash(name) for name in _bundled_names()}
    assert actual == PINNED_PRESET_HASHES


def test_every_bundled_application_tree_is_pinned_and_unchanged():
    """Every application the presets ship is classified here, at its pinned digest."""
    shipped = PRESET_APPS_DIR.iterdir() if PRESET_APPS_DIR.is_dir() else ()
    actual = {path.name: app_tree_digest(path) for path in shipped}
    assert actual == PINNED_APP_TREE_DIGESTS


def test_hashing_does_not_mutate_the_callers_dict(tmp_path):
    """The caller's dict survives hashing unchanged.

    ``_hash_resolved_profile`` resolves ``extends`` and folds in file material
    to build what it digests, and every caller keeps using the dict it passed
    in afterwards.
    """
    raw = {"name": "Demo", "provider": "anthropic", "model": "claude-haiku-4-5"}
    _hash_resolved_profile(raw, tmp_path / "profile.yml")
    assert raw == {"name": "Demo", "provider": "anthropic", "model": "claude-haiku-4-5"}
