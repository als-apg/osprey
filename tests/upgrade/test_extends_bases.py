"""Every entry that reads profile documents finds the ``extends`` base a build finds.

A build lays a file of ``profiles/`` over ``profile.yml`` before it follows
``extends``, so such a variant names its base from the root; a base only a
variant names is read all the same. A by-hand entry also finds the base of a
file that is not valid YAML, and a retired key a ``<<`` merges in.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES

#: What each entry looks for, by slug, as the text of a base.
STEPS = {
    "retire-requires-osprey-version": "requires_osprey_version: '>=2026.8.0'\nname: Base\n",
    "roster-keys-to-tier": (
        "config:\n  modules.web_terminals:\n    default_persona: admin\n"  # retired-spelling
    ),
    "writes-enabled-to-writes": "config:\n  control_system.writes_enabled: false\n",
    "drop-governed-approval-policies": "config:\n  approval.tools.channel_write: always\n",
    "drop-gallery-write-key": "name: Base\nconfig:\n  web.scaffold_gallery: {}\n",
    "live-standin-to-standin": "connector: live_standin\n",
    "serving-served-to-container": (
        "config:\n  control_system.connector.virtual_accelerator.serving: served\n"
    ),
    "drop-instruction-keys": "name: Base\nclaude_md_template: CLAUDE.md.j2\n",
    "landing-group-type-shared": (
        "config:\n  modules.web_terminals:\n    landing:\n      groups:\n        - type: apps\n"
    ),
    "channel-directory-keys": "config:\n  pv_directory:\n    type: channelfinder\n",
    "drop-tolerated-keys": "name: Base\nconfig:\n  lattice_dashboard.auto_launch: true\n",
}
CHECKS = {
    "roster-keys-to-tier-by-hand": STEPS["roster-keys-to-tier"],
    "writes-enabled-to-writes-by-hand": STEPS["writes-enabled-to-writes"],
    "live-standin-to-standin-by-hand": STEPS["live-standin-to-standin"],
    "app-lines-to-shown-by-hand": "apps:\n  trim:\n    shown: true\n",
    "channel-directory-keys-by-hand": STEPS["channel-directory-keys"],
    "write-tools-to-server-writes": "config:\n  control_system.write_tools: [channel_write]\n",
    "rule-required-skill-rename": "skills:\n  - skills/diagnose\n",
    "published-password-defaults": "env:\n  defaults:\n    OSPREY_AUTH_PW_ALICE: alice\n",
    "orbit-bump-app-removed": "apps:\n  orbit-bump: {}\n",
}


def _code(slug: str, name: str) -> ModuleType:
    [folder] = [d for d in DEPLOYMENT_ENTRIES.iterdir() if d.name.partition("-")[2] == slug]
    module_name = f"_extends_bases_{folder.name}".replace("-", "_")
    spec = importlib.util.spec_from_file_location(module_name, folder / name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _deployment(root: Path, base: str, variant: str = "extends: bases/shared.yml\n") -> Path:
    files = {
        "profile.yml": "name: Demo\n",
        "profiles/lab.yml": variant,
        "bases/shared.yml": base,
        "agent/skills/diagnose/SKILL.md": "---\nname: diagnose\n---\n",
    }
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.mark.parametrize("slug", STEPS)
def test_a_step_rewrites_the_base_a_variant_names_from_the_root(tmp_path: Path, slug: str) -> None:
    plan = _code(slug, "step.py").plan(_deployment(tmp_path, STEPS[slug]))
    assert set(plan) == {"bases/shared.yml"}


@pytest.mark.parametrize("slug", CHECKS)
def test_a_check_reads_the_base_a_variant_names_from_the_root(tmp_path: Path, slug: str) -> None:
    left = _code(slug, "check.py").remaining(_deployment(tmp_path, CHECKS[slug]))
    assert left and all("`bases/shared.yml`" in sentence for sentence in left), left


@pytest.mark.parametrize("slug", CHECKS)
def test_a_check_reads_the_base_of_a_file_that_is_not_valid_yaml(tmp_path: Path, slug: str) -> None:
    broken = "extends: bases/shared.yml\nconfig: [\n"
    left = _code(slug, "check.py").remaining(_deployment(tmp_path, CHECKS[slug], broken))
    assert any("`bases/shared.yml`" in sentence for sentence in left), left


@pytest.mark.parametrize(
    ("slug", "rel", "text", "says"),
    [
        pytest.param(
            "live-standin-to-standin-by-hand",
            "profile.yml",
            "x-shared: &shared\n  live_standin: {}\nvirtual_accelerator:\n  <<: *shared\n",
            "`profile.yml` line 2 states `virtual_accelerator.live_standin`",
            id="standin",
        ),
        pytest.param(
            "tier-type-to-start-by-hand",
            "tiers/admin.yml",
            "x-shared: &shared\n  type: epics\nconfig:\n  control_system:\n    <<: [*shared]\n",
            "`tiers/admin.yml` line 2 sets `control_system.type: epics`",
            id="login-type",
        ),
    ],
)
def test_a_check_names_a_retired_key_a_merge_brings_in(
    tmp_path: Path, slug: str, rel: str, text: str, says: str
) -> None:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    [sentence] = _code(slug, "check.py").remaining(tmp_path)
    assert sentence.startswith(says)
