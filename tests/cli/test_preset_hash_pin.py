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
    "demo": ("sha256:f418d12d73a3eb23542dc18ee2056bb35e88ed8a9debc66e26a8fb84e59c0dce"),
    "hello-world": ("sha256:ff6d1b0ca8c3339b22fc0b661ef5c353c106bf7e5991a9c18bbdb649bfb1d008"),
    "tiers/admin": ("sha256:7afac12bbe0143038f4bc1e8d7df06b8e5b4f353e7077e5c9f6f8164148cd88e"),
    "tiers/readonly": ("sha256:8d24dbff3b01876824e3fc10ac61595d9e841feddf632064894ceef7e5031a81"),
    "tiers/readwrite": ("sha256:b9d4b4bbc15d569649062636055ae0a9997948679b7ec84228991e287b7df2a3"),
    "tiers/channel-finder": (
        "sha256:fae0acda4aeea5d60ce3815317c71cdeb521c94b8fe386da5b6dac9146dccb5f"
    ),
    "tiers/knowledge": ("sha256:807cebbe516e4e0d58b291d64d502e893823b1408d48c3f38926aef81fc69d9c"),
    "tiers/logbook": ("sha256:615bbc1fe3ad1d3e6101531664e48100159a95bf98178cbdc7daa190f72cb4f1"),
}


# application name -> the digest ``osprey init`` records for its copy in the
# application's ``.provenance``. An application is deploy-visible source as a
# preset is: moving its digest reports every copy in a deployment as drifted.
PINNED_APP_TREE_DIGESTS: dict[str, str] = {
    "lattice": ("sha256:14837ac41827b4b2b4f5e8b5983c6fdb56ca3ce45d3debbf0ecb6800059e0598"),
    "panel-builder": ("sha256:01214932e30db031df05826f0b3840a1270b0045b1c8dc340a17eb33d261abdb"),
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
