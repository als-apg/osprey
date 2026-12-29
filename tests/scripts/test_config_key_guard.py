"""Suite wrapper for the config-key resurrection guard.

Two halves, and the second is the load-bearing one.

The first asserts the guard is green on this tree. The second injects one
synthetic violation per failure mode and asserts the guard goes RED. A guard
nobody has seen fail is indistinguishable from a guard wired to nothing — which
is the exact defect the manifest's own back-test exists to catch, and which four
of its first twenty-two orphan regexes turned out to be. Every check the guard
performs therefore has a negative control here.
"""

from __future__ import annotations

import copy
import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
GUARD_PATH = REPO_ROOT / "scripts" / "check_config_keys.py"


def _load_guard_module():
    spec = importlib.util.spec_from_file_location("check_config_keys", GUARD_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # import-time required because scripts/ is not a package: check_config_keys.py
    # is loaded by path and registered in sys.modules before exec so @dataclass can
    # resolve annotations through cls.__module__.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


guard_module = _load_guard_module()
ConfigKeyGuard = guard_module.ConfigKeyGuard
MANIFEST = guard_module.load_manifest(guard_module.DEFAULT_MANIFEST)

Mutation = Callable[[dict[str, Any]], None]


def make_guard(mutate: Mutation | None = None, root: Path = REPO_ROOT) -> Any:
    """A guard over *root* with an optionally doctored copy of the manifest."""
    manifest = copy.deepcopy(MANIFEST)
    if mutate is not None:
        mutate(manifest)
    return ConfigKeyGuard(root, manifest)


def modes(guard: Any) -> list[str]:
    return [failure.mode for failure in guard.result.failures]


def details(guard: Any) -> str:
    return "\n".join(str(failure) for failure in guard.result.failures)


# ── the tree is clean ────────────────────────────────────────────────────


def test_guard_is_green_on_this_tree():
    # Through the CLI, so this one full run also proves the exit-0 path; main()
    # prints every failure before returning 1, and pytest shows that output.
    assert guard_module.main([]) == 0, "config-key guard failed; its failures are printed above"


def test_manifest_carries_every_required_section():
    for section in guard_module.REQUIRED_SECTIONS:
        assert section in MANIFEST


def test_render_matrix_still_covers_every_conditional_branch():
    """The matrix must exercise each Jinja branch the audited keys live in.

    If it stops, the union shrinks and every check built on it weakens without
    anything going red — so the discriminating keys are asserted directly.

    The guard enforces both arms: the key is in the union, and the framework
    template is its ONLY author. Mere presence is not enough, because a key a
    preset also spells stays in the union after the matrix stops rendering its
    branch, and the check would then pass on the preset's copy.
    """
    guard = make_guard()
    guard.check_branch_self_test()
    assert guard.result.ok, details(guard)


def test_approval_matcher_parser_extracts_tool_names():
    """An empty governed set means a broken parser, not a permissive config.

    Matchers are single tokens and ``_`` is a word character, so the obvious
    identifier findall silently returns the whole ``mcp__server__tool`` matcher
    and every governed set comes back empty — and equal to nothing.
    """
    guard = make_guard()
    assert guard.governed_tools("demo")


def test_line_anchored_regexes_are_matched_with_re_m():
    """Every manifest regex is written against line starts, grep-style.

    Without ``re.M`` a ``^`` anchors at the start of the whole file, so each of
    these patterns silently reports zero matches — and a check that reports zero
    matches is exactly what an orphan-site check reports on success. The whole
    manifest would go green while testing nothing.
    """
    anchored = [
        site["regex"]
        for sites in MANIFEST["orphan_sites"].values()
        for site in sites
        if site["regex"].startswith("^")
    ]
    assert anchored, "expected the manifest to carry line-anchored orphan regexes"

    # Orphan regexes match zero on the branch by construction, so the engine is
    # proved on a line-anchored pattern that DOES match.
    guard = make_guard()
    text = guard.joined("src/osprey/templates")
    probe = r"^project_name:"
    assert re.findall(probe, text) == [], "^ without re.M anchors at the start of the file"
    assert re.findall(probe, text, re.M), "re.M is what makes ^ mean start-of-line"
    assert guard.count_matches(probe, text) > 0
    assert guard.has_match(probe, text)


def test_path_absence_is_measured_by_git_not_the_filesystem(tmp_path):
    """A deleted package leaves ``__pycache__`` behind in any tree that ran it.

    ``Path.exists()`` therefore reports the module as still present on a
    developer worktree while CI, which never imported it, stays green.
    """
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, timeout=60)
    deleted = tmp_path / "src/osprey/services/machine_state/__pycache__"
    deleted.mkdir(parents=True)
    (deleted / "reader.cpython-313.pyc").write_bytes(b"\x00machine_state stale bytecode")

    guard = make_guard(root=tmp_path)
    assert deleted.exists()
    assert guard.tracked_files("src/osprey/services/machine_state") == []


def test_cli_exits_nonzero_when_the_manifest_is_violated(tmp_path, monkeypatch):
    doctored = copy.deepcopy(MANIFEST)
    doctored["deleted"].append("system.timezone")
    manifest_path = tmp_path / "config_key_manifest.yml"
    manifest_path.write_text(yaml.safe_dump(doctored))

    # Only check_deleted runs, through the real run(); the full clean run is
    # test_guard_is_green_on_this_tree's.
    for name in dir(ConfigKeyGuard):
        if name.startswith("check_") and name != "check_deleted":
            monkeypatch.setattr(ConfigKeyGuard, name, lambda self, *_, **__: None)
    assert guard_module.main(["--manifest", str(manifest_path)]) == 1


# ── one negative control per failure mode ────────────────────────────────


def test_mode_1_unmapped_rendered_key_goes_red():
    def drop_a_mapped_key(manifest):
        del manifest["keys"]["web.theme"]

    guard = make_guard(drop_a_mapped_key)
    guard.check_unmapped_keys()
    assert "unmapped-key" in modes(guard)
    assert "web.theme" in details(guard)


def test_the_union_covers_both_sources():
    """A key from each side, so neither half can quietly stop contributing.

    The framework template and the presets are the two authors of a rendered
    config, and every check here is built on their union. If one dropped out,
    the union would shrink and the whole manifest would go green against half
    the configuration.
    """
    union = make_guard().union()

    assert union["claude_code.provider"] == {guard_module.FRAMEWORK_SOURCE}, (
        "a derived key comes from the framework template alone"
    )
    assert guard_module.FRAMEWORK_SOURCE not in union["approval.enabled"], (
        "an operator-stated key comes from the presets alone"
    )
    roots = {guard_module.preset_id(rel) for rel in MANIFEST["render_contexts"]["presets"]}
    apps = set(make_guard().resolved_apps())
    # Every app is composed over the host, so a host fact reaches each app render.
    assert union["approval.enabled"] == roots | apps


def test_leaves_below_a_data_map_are_not_demanded():
    """Provider, render and layout NAMES are the deployment's, not schema.

    Without the skip every render a facility declares would be an unmapped
    key, so this asserts both halves: the names below a data map pass, and the
    data map's own entry is still required.
    """
    guard = make_guard()
    prefixes = guard.data_map_prefixes()
    assert "api.providers" in prefixes
    assert "modules.web_terminals.renders" in prefixes

    below = [
        path for path in guard.union() if any(path.startswith(f"{prefix}.") for prefix in prefixes)
    ]
    assert below, "the shipped presets are supposed to populate at least one data map"
    assert not (set(below) & set(MANIFEST["keys"])), (
        "a data map's leaves must not be enumerated in the manifest"
    )

    # The render catalog is written by the build, so no union source carries
    # it; the provider catalog is the data map the union populates.
    def stop_calling_it_a_data_map(manifest):
        del manifest["keys"]["api.providers"]["data-map"]

    demanding = make_guard(stop_calling_it_a_data_map)
    demanding.check_unmapped_keys()
    assert "unmapped-key" in modes(demanding)
    assert "api.providers." in details(demanding)


def test_mode_2_unmatched_evidence_regex_goes_red():
    def break_the_evidence(manifest):
        # Only the broken key: the others are test_guard_is_green_on_this_tree's.
        broken = {
            **manifest["keys"]["images.registry"],
            "evidence": "no_reader_spells_this_anywhere",
        }
        manifest["keys"] = {"images.registry": broken}

    guard = make_guard(break_the_evidence)
    guard.check_evidence()
    assert modes(guard) == ["evidence"]
    assert "images.registry" in details(guard)


def test_mode_3_deleted_key_back_in_the_rendered_union_goes_red():
    def resurrect_in_the_union(manifest):
        manifest["deleted"].append("system.timezone")

    guard = make_guard(resurrect_in_the_union)
    guard.check_deleted()
    assert "resurrection" in modes(guard)
    assert "rendered again" in details(guard)


def test_mode_3_deleted_key_in_a_preset_config_override_goes_red():
    """The preset surface reports the FILE, which the union does not.

    Since the presets became half the union, a preset key trips both arms — so
    what this pins is the second one's message: it names the preset file the
    key came back in, which is what an operator has to open.
    """

    def resurrect_in_a_preset(manifest):
        manifest["deleted"].append("modules.web_terminals.enabled")

    guard = make_guard(resurrect_in_a_preset)
    guard.check_deleted()
    assert "resurrection" in modes(guard)
    assert "preset config override" in details(guard)
    assert "demo.yml" in details(guard)


def test_mode_3_deleted_key_in_the_loader_defaults_goes_red():
    """And a third: a key nothing ships but the loader synthesizes."""

    def resurrect_in_the_loader(manifest):
        manifest["deleted"].append("facility_timezone")

    guard = make_guard(resurrect_in_the_loader)
    guard.check_deleted()
    assert "resurrection" in modes(guard)
    assert "synthesizes" in details(guard)


def test_commented_preset_override_of_a_deleted_key_is_detected(tmp_path):
    """A retired key put back as a commented example is still put back.

    That is precisely what ``system.facility_name`` was before this branch
    removed it, so the detector has to see comments — without mistaking prose
    that merely names a key for an override.
    """
    presets = tmp_path / guard_module.PRESET_DIR
    presets.mkdir(parents=True)
    (presets / "probe.yml").write_text(
        "config:\n"
        "  # control_system.connector.timeout: 5.0\n"
        "  # Note that control_system.writes_enabled: gates every write.\n"
    )
    guard = make_guard(root=tmp_path)
    assert guard.commented_preset_overrides("control_system.connector.timeout") == ["probe.yml"]
    assert guard.commented_preset_overrides("control_system.writes_enabled") == []


#: A key whose ``evidence`` regex the manifest's own prose spells UNESCAPED, so
#: the pattern matches the ledger as well as the reader. Picking one that cannot
#: self-match (``cli.theme``, whose regex survives only in its escaped form)
#: makes the silent half of the exclusion test vacuous: it asserts the ledger is
#: excluded using a pattern that would have found nothing there either way.
SELF_MATCHING_EVIDENCE_KEY = "services.qmd.path"


def test_no_upgrade_entry_is_scanned_as_source():
    """An entry spells the keys of an earlier release, which proves no reader."""
    guard = make_guard()
    scanned = [path for root in guard_module.EVIDENCE_ROOTS for path, _text in guard.texts(root)]
    for directory in guard_module.UPGRADE_ENTRY_DIRS:
        assert any((REPO_ROOT / directory).glob("*/entry.yml")), directory
        assert not [path for path in scanned if path.startswith(f"{directory}/")]


def test_the_manifest_is_not_scanned_as_source(monkeypatch):
    """The ledger lives inside the tree it greps, and names every deleted key.

    Both text checks would answer themselves without the exclusion, so both are
    asserted by NEUTRALISING it and watching them break — an implementation that
    skipped the file only for orphan sites would pass on the loud half alone.

    The loud half is the orphan scan: regexes matched their own ``deleted:``
    entries the moment the file moved into the package. The silent half is the
    one that matters — an ``evidence`` regex the manifest itself spells matches
    the entry quoting it, so a key whose reader was deleted would stay green
    forever, and nothing would go red to say so.
    """
    guard = make_guard()
    scanned = {path for path, _text in guard.texts("src/osprey")}
    assert scanned, "the evidence root is supposed to hold files"
    assert not any(Path(path).name == guard_module.MANIFEST_FILENAME for path in scanned), (
        "the manifest must not be scanned as source"
    )

    text = "\n".join(guard.joined(root) for root in guard_module.EVIDENCE_ROOTS)
    a_deleted_key = "channel_finder.explicit_validation_mode"
    assert a_deleted_key in MANIFEST["deleted"]
    assert a_deleted_key not in text, (
        "a deleted key's name reaches the scanned text only from the ledger itself"
    )

    an_evidence_regex = MANIFEST["keys"][SELF_MATCHING_EVIDENCE_KEY]["evidence"]
    assert guard.has_match(an_evidence_regex, text), "the real reader must still match"
    assert not guard.has_match(
        an_evidence_regex, "\n".join(t for _p, t in guard.texts("src/osprey/profiles"))
    ), "the only match under profiles/ would have been the manifest entry quoting it"

    # Neutralise the exclusion. The text cache is keyed on (root, rel_root) and
    # not on the filename rule, so it is cleared on both sides of the mutation.
    guard_module._TEXT_CACHE.clear()
    try:
        monkeypatch.setattr(guard_module, "MANIFEST_FILENAME", "not-the-ledger.yml")
        unguarded = make_guard()
        assert any(
            Path(path).name == "config_key_manifest.yml"
            for path, _text in unguarded.texts("src/osprey")
        ), "neutralising the rule is supposed to let the ledger into the scan"

        unguarded.check_orphan_sites()
        assert "orphan-site" in modes(unguarded), (
            "the loud half: orphan regexes match their own `deleted:` entries"
        )

        profiles_only = "\n".join(t for _p, t in unguarded.texts("src/osprey/profiles"))
        assert unguarded.has_match(an_evidence_regex, profiles_only), (
            "the silent half: the ledger answers the evidence check on its own, so a "
            "key whose reader was deleted would never go red"
        )
    finally:
        guard_module._TEXT_CACHE.clear()


# The orphan-site controls below replace the manifest's sites with their
# synthetic one, so the check scans only what the control is about; the real
# sites' green verdict is test_guard_is_green_on_this_tree's.

#: Cheap clean sites to put ahead of a control's synthetic site, as the real
#: ones were: a root under an absent path (skipped) and then a clean root in
#: one site, and a clean site after it, so the synthetic site is only reached
#: by a scan that goes on past a skipped root, a clean root and a clean key.
_EARLIER_CLEAN_SITES = [
    {
        "root": ["src/osprey/connectors", "src/osprey/deployment/host_ports.py"],
        "regex": "(?!)",
        "why": "a skipped root, then a clean one",
    },
    {"root": "src/osprey/deployment/host_ports.py", "regex": "(?!)", "why": "a clean site"},
]


def test_mode_4_orphan_site_regex_matching_again_goes_red():
    def resurrect_a_code_site(manifest):
        assert "src/osprey/connectors" in [e["path"] for e in manifest["absent_paths"]]
        manifest["orphan_sites"] = {
            "earlier": _EARLIER_CLEAN_SITES,
            "synthetic": [
                {"root": "src/osprey/templates", "regex": "osprey", "why": "negative control"}
            ],
        }

    guard = make_guard(resurrect_a_code_site)
    guard.check_orphan_sites()
    assert "orphan-site" in modes(guard)
    assert "synthetic" in details(guard)
    assert "earlier" not in details(guard)


def test_mode_4_scans_every_root_of_a_multi_root_site():
    """A site's ``root`` may be a list; resurrection under ANY root goes red.

    The applications site grew a second root when the config loader moved to
    the osprey-connectors workspace member, out of src/osprey/utils — a site
    scanning only the old tree would be a green light wired to nothing.
    """

    def resurrect_under_the_second_root(manifest):
        manifest["orphan_sites"] = {
            "synthetic": [
                {
                    "root": [
                        "src/osprey/templates",
                        "packages/osprey-connectors/src/osprey_connectors",
                    ],
                    "regex": "class MockArchiverConnector",
                    "why": "negative control: matches only under the connectors root",
                }
            ]
        }

    guard = make_guard(resurrect_under_the_second_root)
    guard.check_orphan_sites()
    assert "orphan-site" in modes(guard)
    assert "packages/osprey-connectors" in details(guard)


def test_mode_5_all_presets_parity_miss_goes_red():
    def demand_parity_where_none_exists(manifest):
        # web.theme is live in demo, commented in hello-world and
        # absent from the two standalones — deliberately per-preset.
        manifest["keys"]["web.theme"]["all-templates"] = True

    guard = make_guard(demand_parity_where_none_exists)
    guard.check_parity()
    assert "parity" in modes(guard)
    assert "web.theme" in details(guard)


def mark_same_value(key: str) -> Mutation:
    def mark(manifest: dict[str, Any]) -> None:
        manifest["keys"][key]["same-value"] = True

    return mark


def set_stated(guard: Any, preset: str, key: str, value: Any) -> None:
    node = guard.stated_presets()[preset]
    *parents, leaf = key.split(".")
    for part in parents:
        node = node[part]
    node[leaf] = value


@pytest.mark.parametrize(
    ("key", "value"),
    [("system.timezone", "America/New_York"), ("approval.enabled", 1)],
    ids=["a-different-zone", "an-int-for-a-bool"],
)
def test_a_same_value_key_stated_differently_goes_red(key: str, value: Any):
    clean = make_guard(mark_same_value(key))
    clean.check_parity()
    assert clean.result.ok, details(clean)

    guard = make_guard(mark_same_value(key))
    set_stated(guard, "hello-world", key, value)
    guard.check_parity()
    assert "parity" in modes(guard)
    text = details(guard)
    assert key in text
    assert "hello-world" in text
    assert repr(value) in text
    assert "absent" not in text


def test_a_same_value_mark_on_a_divergent_key_goes_red():
    # hooks.debug is false in hello-world and true in demo, on purpose.
    guard = make_guard(mark_same_value("hooks.debug"))
    guard.check_parity()
    assert "parity" in modes(guard)
    text = details(guard)
    assert "hooks.debug" in text
    assert "False in ['hello-world']" in text
    assert "demo" in text


@pytest.mark.parametrize(
    ("key", "message"),
    [
        # web.theme is live only in demo; services.qmd.port
        # reaches the union only through the layout fill, which no preset writes.
        ("web.theme", "compares nothing"),
        ("services.qmd.port", "compares nothing"),
        ("artifact_server", "mark its leaves"),
    ],
)
def test_an_unusable_same_value_mark_goes_red(key: str, message: str):
    guard = make_guard(mark_same_value(key))
    guard.check_parity()
    assert "parity" in modes(guard)
    assert message in details(guard)


def test_the_parity_table_names_exactly_the_value_marked_keys():
    """The human table and the manifest marks are one set of keys.

    The table's value column stays prose for the reader; only keys are compared,
    so no value is checked in two places.
    """
    doc = (REPO_ROOT / "scripts" / "config_key_parity.md").read_text()
    start = doc.index("## All-presets")
    end = doc.index("\n## ", start)
    rows = re.findall(r"^\| `([^`]+)` \| ([^|]+?) \|", doc[start:end], re.M)
    assert rows
    keys = MANIFEST["keys"]
    for key, _value in rows:
        assert keys[key].get("all-templates"), f"{key} is in the table without all-templates"
    everywhere = {key for key, value in rows if value.endswith("everywhere")}
    marked = {
        k
        for k, s in keys.items()
        if isinstance(s, dict) and s.get("all-templates") and s.get("same-value")
    }
    assert everywhere == marked
    for key, value in rows:
        if value == "diverges":
            assert not keys[key].get("same-value"), f"{key} diverges but carries same-value"


DEMO = "src/osprey/profiles/presets/demo.yml"
HELLO_WORLD = "src/osprey/profiles/presets/hello-world.yml"


def copy_presets(tmp_path: Path) -> Path:
    """A temp root holding just the presets the markers live in.

    The stanzas moved out of the app templates and into the presets when the
    templates were deleted: the preset is the file ``osprey init`` copies out as
    ``profile.yml``, so it is the document an operator can actually find a panel
    port in.
    """
    for rel in MANIFEST["render_contexts"]["presets"]:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, target)

    clean = make_guard(root=tmp_path)
    clean.check_panel_port_markers()
    assert clean.result.ok, "the copied presets should start clean:\n" + details(clean)
    return tmp_path


def test_panel_port_stanzas_are_reconciled_with_the_live_registry():
    """The default argument must be the real registry, not a copy of it.

    Every control below injects a registry_keys set, so without this the checks
    could be reconciling against nothing at all in the real run.
    """
    from osprey.registry.web import FRAMEWORK_WEB_SERVERS

    guard = make_guard()
    markers = guard.panel_port_markers()
    assert set().union(*markers.values()) == set(FRAMEWORK_WEB_SERVERS)
    guard.check_panel_port_markers()
    assert guard.result.ok, details(guard)


def test_mode_6_marker_naming_a_panel_that_does_not_exist_goes_red(tmp_path):
    """A count-based check cannot see this: renaming preserves the count."""
    root = copy_presets(tmp_path)
    victim = root / DEMO
    before = victim.read_text()
    victim.write_text(before.replace("osprey:panel-port okf", "osprey:panel-port okf_panel"))
    assert victim.read_text().count(guard_module.PANEL_PORT_MARKER) == before.count(
        guard_module.PANEL_PORT_MARKER
    ), "the injected fault must leave the marker COUNT untouched"

    guard = make_guard(root=root)
    guard.check_panel_port_markers()
    assert "panel-port" in modes(guard)
    assert "okf_panel" in details(guard)
    assert "not FRAMEWORK_WEB_SERVERS entries" in details(guard)


def test_mode_6_registered_server_with_no_stanza_anywhere_goes_red(tmp_path):
    """A newly registered web server that no preset documents."""
    root = copy_presets(tmp_path)
    from osprey.registry.web import FRAMEWORK_WEB_SERVERS

    guard = make_guard(root=root)
    guard.check_panel_port_markers(registry_keys=set(FRAMEWORK_WEB_SERVERS) | {"timing_panel"})
    assert "panel-port" in modes(guard)
    assert "timing_panel" in details(guard)


def test_mode_6_full_set_documented_nowhere_goes_red(tmp_path):
    """Coverage can hold while no single preset shows an operator all of them.

    Moving one stanza out of the reference preset into a minimal one keeps the
    union complete, so the coverage claim cannot be what fires. The per-preset
    map also objects to both edits, which is correct — each preset really has
    drifted — so this asserts the third claim's own message specifically.
    """
    root = copy_presets(tmp_path)
    reference = root / DEMO
    reference.write_text(reference.read_text().replace("# osprey:panel-port system_health", "#"))
    minimal = root / HELLO_WORLD
    minimal.write_text(minimal.read_text() + "\n# osprey:panel-port system_health\n")

    guard = make_guard(root=root)
    markers = guard.panel_port_markers()
    from osprey.registry.web import FRAMEWORK_WEB_SERVERS

    assert set().union(*markers.values()) == set(FRAMEWORK_WEB_SERVERS), (
        "the union must stay complete, or this would fire on coverage instead"
    )
    guard.check_panel_port_markers()
    assert "panel-port" in modes(guard)
    assert "no single preset documents the full panel-port set" in details(guard)


def test_kept_reader_names_are_present_in_src_but_never_grepped():
    """Deleted keys with deliberate surviving readers must not turn the guard red.

    ``generate_tree_preview`` is a kept utility, so its name is in ``src/``
    BY DESIGN, and a guard that grepped deleted key names across the tree would
    go permanently red against intended code — which is why the deleted list is enforced against the rendered union,
    the presets and the loader, but never against source text.

    The first assertion is what makes this discriminating rather than
    decorative: it proves the trap is ARMED, i.e. a naive deleted-name grep
    really would hit every one of these. Without it the test would still pass on
    an implementation that had quietly stopped looking at anything at all.
    """
    guard = make_guard()
    src = "\n".join(guard.joined(root) for root in guard_module.EVIDENCE_ROOTS)

    covered = {name for entry in MANIFEST["kept_readers"].values() for name in entry["covers"]}
    assert covered, "the manifest is supposed to record deliberate surviving readers"
    leaves = {name.rsplit(".", 1)[-1] for name in covered}

    unarmed = sorted(leaf for leaf in leaves if leaf not in src)
    assert not unarmed, (
        f"these kept-reader names are absent from {' and '.join(guard_module.EVIDENCE_ROOTS)}, so this "
        f"test could not detect a deleted-name grep being added: {unarmed}"
    )

    # The two checks that consume the `deleted` list must stay silent anyway.
    guard.check_deleted()
    guard.check_orphan_sites()
    assert guard.result.ok, "the guard fired on a deliberate surviving reader:\n" + details(guard)


# ── negative controls for the manifest's other sections ──────────────────


def test_phantom_manifest_key_goes_red():
    def add_a_key_nothing_renders(manifest):
        manifest["keys"]["invented.key"] = {"evidence": "osprey"}

    guard = make_guard(add_a_key_nothing_renders)
    guard.check_phantom_keys()
    assert "phantom-key" in modes(guard)


def test_a_rendered_key_marked_unrendered_goes_red():
    """``rendered: false`` is read in BOTH directions, or it is a one-way escape.

    Skipped only when the key is absent, the flag rots silently in exactly the
    direction the phantom check exists to catch: a key that starts being shipped
    keeps a marking saying nothing ships it, and the prose beside it goes on
    describing a commented example while a preset writes the key live. The
    virtual-accelerator ``limits_checking`` paths, live in ``demo``,
    are keys of that kind.

    The failure has to name the source, because the fix is to say what ships it.
    """

    def mark_a_shipped_key_unrendered(manifest):
        manifest["keys"]["web.theme"]["rendered"] = False

    guard = make_guard(mark_a_shipped_key_unrendered)
    assert "web.theme" in guard.union(), "the control needs a key something really renders"

    guard.check_phantom_keys()
    assert "phantom-key" in modes(guard)
    assert "web.theme" in details(guard)
    assert "demo" in details(guard), "the failure must name what renders it"


def test_manifest_defaults_column_is_complete():
    """The whole default column, checked against the live manifest.

    Deliberately not folded into ``test_guard_is_green_on_this_tree``: that one
    runs the full guard, which renders the framework template and resolves
    every preset, and the column is a property of the MANIFEST alone. Keeping
    it separate is
    what lets the column stay pinned while the render side is being repointed —
    a rendering failure must not be able to take this assertion down with it,
    because a column nobody checks is a column that rots.
    """
    guard = make_guard()
    guard.check_defaults()
    assert guard.result.ok, details(guard)


def test_manifest_self_consistency_holds_without_rendering():
    """Every manifest-only check, run together against the live manifest.

    These ask nothing of the render: they read the manifest and the
    source tree. Running them as one test says plainly which properties survive
    independently of the render matrix.
    """
    guard = make_guard()
    guard.check_defaults()
    guard.check_covered_by_chains()
    guard.check_evidence()
    guard.check_evidence_vacuity()
    guard.check_preset_counts()
    assert guard.result.ok, details(guard)


def test_missing_default_goes_red():
    """A key with no `default:` is a hole, not a key with no default."""

    def drop_the_default(manifest):
        del manifest["keys"]["cli.theme"]["default"]

    guard = make_guard(drop_the_default)
    guard.check_defaults()
    assert "default" in modes(guard)
    assert "cli.theme" in details(guard)


def test_required_on_a_non_posture_key_goes_red():
    """`required` documents a refusal, so it may not be spelled where none happens."""

    def demand_a_key_the_build_does_not(manifest):
        manifest["keys"]["cli.theme"]["default"] = "required"

    guard = make_guard(demand_a_key_the_build_does_not)
    guard.check_defaults()
    assert "default" in modes(guard)
    assert "cli.theme" in details(guard)


def test_posture_floor_key_losing_required_goes_red():
    """The other direction: a floor key must not acquire an invented fallback."""

    def invent_a_fallback(manifest):
        manifest["keys"]["hooks.debug"]["default"] = False

    guard = make_guard(invent_a_fallback)
    guard.check_defaults()
    assert "default" in modes(guard)
    assert "hooks.debug" in details(guard)


@pytest.mark.parametrize(
    "key",
    [
        # `derived` with no note is the escape hatch the note rule exists to close.
        pytest.param("services.qmd.port", id="derived"),
        # The note rule binds both sentinels, not just `derived`.
        pytest.param("services.qmd.path", id="no-fallback"),
        # `required` names no fallback, so it has to name the accepted values.
        # A reader holding only the ledger otherwise sees "you must set this" with
        # nowhere to learn what may be set.
        pytest.param("control_system.type", id="required"),
    ],
)
def test_a_default_without_its_note_goes_red(key):
    """A sentinel default (`derived`, `no_fallback`, `required`) must carry a note."""

    def strip_the_note(manifest):
        manifest["keys"][key].pop("default_note", None)

    guard = make_guard(strip_the_note)
    guard.check_defaults()
    assert "default" in modes(guard)
    assert key in details(guard)


@pytest.mark.parametrize("misspelling", ["no_fallback", "Derived", "N/A", " required "])
def test_near_miss_sentinel_goes_red(misspelling):
    """A sentinel spelled wrong is read as a literal by every other check.

    That is the silent failure: `no_fallback` skips the note rule and would be
    rendered by `osprey config --defaults` as if it were a real default value.
    """

    def mistype_the_sentinel(manifest):
        manifest["keys"]["cli.theme"]["default"] = misspelling

    guard = make_guard(mistype_the_sentinel)
    guard.check_defaults()
    assert "default" in modes(guard)
    assert "cli.theme" in details(guard)


def test_note_on_a_required_default_stays_green():
    """`required` says no fallback exists; the note says which values are legal.

    A key whose admissible values are a closed set has nowhere else to name
    them for a reader holding only `osprey config --defaults`, so the note is
    the answer rather than an excuse for a missing one.
    """

    def name_the_legal_values(manifest):
        manifest["keys"]["hooks.debug"]["default_note"] = "true or false, nothing else"

    guard = make_guard(name_the_legal_values)
    guard.check_defaults()
    assert modes(guard) == []


def test_note_on_a_literal_default_goes_red():
    """A literal is the whole answer; a note beside one means the wrong sentinel."""

    def explain_a_literal(manifest):
        manifest["keys"]["cli.theme"]["default_note"] = "something about the theme"

    guard = make_guard(explain_a_literal)
    guard.check_defaults()
    assert "default" in modes(guard)
    assert "cli.theme" in details(guard)


@pytest.mark.parametrize(
    "note",
    [
        "Commented in the two presets that ship an `ariel:` block.",
        "Unset in all four presets.",
        "Present in both root presets.",
        "Present in both the presets.",
        "Set in both of the presets.",
        "Unset in two of the presets.",
        "Stated in both the shipped presets.",
        "Two presets per deployment state it.",
    ],
)
def test_a_note_counting_presets_goes_red(note):
    """A count of presets restates `render_contexts.presets` and goes stale."""

    def count_the_presets(manifest):
        manifest["keys"]["cli.theme"]["note"] = note

    guard = make_guard(count_the_presets)
    guard.check_preset_counts()
    assert modes(guard) == ["preset-count"]
    assert "cli.theme" in details(guard)


@pytest.mark.parametrize(
    "note",
    [
        "Commented in the presets.",
        "Present in every root preset.",
        "no two presets state it",
        "at least two presets stating",
        "fewer than two presets",
        "the one preset whose tree ships it",
        "the same one the presets ship",
        "One preset's config as its deploying build writes it.",
        "One preset is narrower than attaching it to a whole server suggests",
        "one job per preset",
    ],
)
def test_a_note_naming_the_presets_without_a_count_stays_green(note):
    def name_the_presets(manifest):
        manifest["keys"]["cli.theme"]["note"] = note

    guard = make_guard(name_the_presets)
    guard.check_preset_counts()
    assert guard.result.ok, details(guard)


def _copy_preset_pages(root: Path, pages: tuple[str, ...]) -> None:
    for rel in pages:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, target)


@pytest.mark.parametrize("rel", guard_module.PRESET_PROSE_FILES)
def test_a_page_counting_presets_goes_red(tmp_path, rel):
    """A page that describes presets is read by the same check as the manifest."""
    _copy_preset_pages(tmp_path, guard_module.PRESET_PROSE_FILES)
    page = tmp_path / rel
    page.write_text(
        page.read_text(encoding="utf-8") + "\nPresent in the two presets.\n", encoding="utf-8"
    )

    guard = make_guard(root=tmp_path)
    guard.check_preset_counts()
    assert modes(guard) == ["preset-count"]
    assert f"{rel}:" in details(guard)


def test_a_count_wrapped_across_lines_goes_red(tmp_path):
    """Markdown wraps; a count split by a line break is still a count."""
    rel = "scripts/config_key_parity.md"
    _copy_preset_pages(tmp_path, guard_module.PRESET_PROSE_FILES)
    page = tmp_path / rel
    text = page.read_text(encoding="utf-8") + "\nMust appear in both shipped\nroot presets.\n"
    page.write_text(text, encoding="utf-8")
    line = text.splitlines().index("Must appear in both shipped") + 1

    guard = make_guard(root=tmp_path)
    guard.check_preset_counts()
    assert modes(guard) == ["preset-count"]
    assert f"{rel}:{line} " in details(guard)


@pytest.mark.parametrize("missing", guard_module.PRESET_PROSE_FILES)
def test_a_missing_preset_page_goes_red(tmp_path, missing):
    """The guard names the pages it reads; a moved page must move the guard too."""
    present = tuple(rel for rel in guard_module.PRESET_PROSE_FILES if rel != missing)
    _copy_preset_pages(tmp_path, present)

    guard = make_guard(root=tmp_path)
    guard.check_preset_counts()
    assert modes(guard) == ["preset-count"]
    assert missing in details(guard)


def test_a_count_inside_a_declared_exception_stays_green(tmp_path, monkeypatch):
    """A declared phrase excuses the count inside it and nothing beside it."""
    rel = "scripts/config_key_parity.md"
    _copy_preset_pages(tmp_path, guard_module.PRESET_PROSE_FILES)
    page = tmp_path / rel
    page.write_text(
        page.read_text(encoding="utf-8") + "\nThe lane (two presets) runs nightly.\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(
        guard_module.PRESET_COUNT_EXCEPTIONS, rel, {"The lane (two presets)": "a planted name"}
    )

    guard = make_guard(root=tmp_path)
    guard.check_preset_counts()
    assert guard.result.ok, details(guard)


def test_an_exception_excuses_nothing_outside_its_own_file(tmp_path, monkeypatch):
    """A declared phrase copied into another listed page is a count there."""
    declared = ".github/workflows/ci.yml"
    phrase = "The lane (two presets)"
    rel = "scripts/config_key_parity.md"
    monkeypatch.setitem(guard_module.PRESET_COUNT_EXCEPTIONS, declared, {phrase: "a planted name"})
    _copy_preset_pages(tmp_path, guard_module.PRESET_PROSE_FILES)
    for holder in (declared, rel):
        page = tmp_path / holder
        page.write_text(page.read_text(encoding="utf-8") + f"\n{phrase}\n", encoding="utf-8")

    guard = make_guard(root=tmp_path)
    guard.check_preset_counts()
    assert modes(guard) == ["preset-count"]
    assert f"{rel}:" in details(guard)


def test_an_exception_its_file_does_not_hold_goes_red(monkeypatch):
    """An exception leaves with the text it excused."""
    rel = "scripts/config_key_parity.md"
    phrase = "A lane no file names (two presets)"
    monkeypatch.setitem(guard_module.PRESET_COUNT_EXCEPTIONS, rel, {phrase: "a planted name"})

    guard = make_guard()
    guard.check_preset_counts()
    assert modes(guard) == ["preset-count"]
    assert phrase in details(guard)
    assert rel in details(guard)


def test_dangling_covered_by_chain_goes_red():
    def point_at_a_missing_parent(manifest):
        manifest["keys"]["approval.tools.execute"] = {"covered-by": "not.a.manifest.key"}

    guard = make_guard(point_at_a_missing_parent)
    guard.check_covered_by_chains()
    assert "evidence" in modes(guard)
    assert "not.a.manifest.key" in details(guard)


def test_vacuous_bare_word_evidence_goes_red():
    """The threshold that retired 62 first-draft regexes has to still bite."""

    def swap_in_a_bare_word(manifest):
        manifest["keys"]["facility.name"] = {"evidence": "port"}

    guard = make_guard(swap_in_a_bare_word)
    guard.check_evidence_vacuity()
    assert "evidence" in modes(guard)
    assert "vacuous" in details(guard)


def test_wrong_governed_set_claim_goes_red():
    def overstate_the_claim(manifest):
        manifest["governed_sets"]["claims"]["channel-finder"]["tools"].append("channel_write")

    guard = make_guard(overstate_the_claim)
    guard.check_governed_sets()
    assert "governed-set" in modes(guard)
    assert "channel-finder" in details(guard)


def test_governed_claims_are_the_logbook_and_channel_finder_apps():
    claims = MANIFEST["governed_sets"]["claims"]
    assert set(claims) == {"logbook", "channel-finder"}
    for name, claim in claims.items():
        assert claim["preset"] == f"{guard_module.PRESET_DIR}/tiers/{name}.yml"
        assert claim["exhaustive"] is True


def test_an_empty_governed_claims_mapping_goes_red():
    """No claims at all is not a pass: every shipped claim would go unchecked."""

    def drop_every_claim(manifest):
        manifest["governed_sets"]["claims"] = {}

    guard = make_guard(drop_every_claim)
    guard.check_governed_sets()
    assert "governed-set" in modes(guard)
    assert "claims is empty" in details(guard)


def test_the_logbook_claim_is_measured_from_the_app_render():
    """The logbook login governs its write pair; the host's machine tools are gone."""
    tools = make_guard().governed_tools("logbook")
    assert {"entry_create", "entry_publish"} <= tools
    assert not tools & {"channel_write", "execute", "control_target_set", "queue_add"}


def test_missing_keeps_asset_goes_red():
    def point_at_a_deleted_asset(manifest):
        manifest["keeps"] = [{"path": "src/osprey/templates/apps/demo/gone.json.j2"}]

    guard = make_guard(point_at_a_deleted_asset)
    guard.check_keeps()
    assert "keeps" in modes(guard)


def test_resurrected_absent_path_goes_red():
    def point_at_a_path_that_still_exists(manifest):
        manifest["absent_paths"] = [{"path": "src/osprey/utils", "assert": "absent"}]

    guard = make_guard(point_at_a_path_that_still_exists)
    guard.check_absent_paths()
    assert "absent-path" in modes(guard)


def test_missing_orphan_site_root_goes_red():
    def name_a_root_that_is_gone(manifest):
        manifest["orphan_sites"] = {
            "synthetic": [
                {"root": "src/osprey/never_existed", "regex": "x", "why": "negative control"}
            ]
        }

    guard = make_guard(name_a_root_that_is_gone)
    guard.check_orphan_sites()
    assert "orphan-site" in modes(guard)
    assert "synthetic" in details(guard)


def test_orphan_site_root_owned_by_an_absent_path_stays_green():
    """A root kept for the back-test after its tree was deleted is the absent-path check's."""

    def name_a_deleted_root_asserted_absent(manifest):
        manifest["orphan_sites"] = {
            "synthetic": [
                {"root": "src/osprey/never_existed/sub", "regex": "x", "why": "kept root"}
            ]
        }
        manifest["absent_paths"] = [{"path": "src/osprey/never_existed", "assert": "absent"}]

    guard = make_guard(name_a_deleted_root_asserted_absent)
    guard.check_orphan_sites()
    assert "orphan-site" not in modes(guard)


def test_uncovered_conditional_branch_goes_red():
    def name_a_key_the_matrix_never_renders(manifest):
        manifest["render_contexts"]["self_test_keys"]["enable_hierarchical"] = "never.rendered"

    guard = make_guard(name_a_key_the_matrix_never_renders)
    guard.check_branch_self_test()
    assert "branch-self-test" in modes(guard)


def test_a_self_test_key_a_preset_also_spells_goes_red():
    """A shared key cannot detect a shrunk matrix, so the check refuses one.

    It would stay in the union on the preset's copy after the framework stopped
    rendering its branch, and the self-test would go on passing — silence in the
    one place the manifest built a tripwire. The mutation walks one path up from
    the real ``ariel_server_on`` key to its parent block, which the framework
    template and every preset render, so it is the realistic way this rots:
    an edit that keeps the key plausible while dropping what made it decisive.
    """

    def point_it_at_a_key_the_presets_share(manifest):
        manifest["render_contexts"]["self_test_keys"]["ariel_server_on"] = (
            "ariel.enhancement_modules.semantic_processor.model"
        )

    guard = make_guard(point_it_at_a_key_the_presets_share)
    shared = guard.union()["ariel.enhancement_modules.semantic_processor.model"]
    assert guard_module.FRAMEWORK_SOURCE in shared and len(shared) > 1, (
        "the control needs a key the framework and a preset both render"
    )

    guard.check_branch_self_test()
    assert "branch-self-test" in modes(guard)
    assert "must come from the framework template" in details(guard)


def _write_manifest(root: Path, body: str) -> Path:
    """Put *body* where the guard looks for the ledger under *root*."""
    path = root / "src" / "osprey" / "profiles" / "config_key_manifest.yml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


@pytest.mark.parametrize(
    "comment",
    ["  # an ordinary paragraph about the block below", "  # \u2500\u2500 A section \u2500\u2500"],
)
def test_a_default_line_after_a_comment_goes_red(tmp_path, comment):
    """A stranded `default:` is bound to whatever precedes the comment.

    It reads correctly until someone inserts an entry between the comment and
    the stray line, at which point the new entry silently takes the default and
    the defaults check reports the wrong key. Both comment shapes are pinned:
    the fragility is the comment standing in the way, not whether it happens to
    be a section header.
    """
    _write_manifest(
        tmp_path,
        "keys:\n"
        "  alpha:\n"
        "    evidence: 'alpha'\n"
        f"{comment}\n"
        "    default: {}\n"
        "  beta:\n"
        "    evidence: 'beta'\n"
        "    default: {}\n",
    )

    guard = make_guard(root=tmp_path)
    guard.check_manifest_layout()
    assert "layout" in modes(guard)
    assert "line 5" in details(guard)


def test_a_default_line_inside_its_entry_stays_green(tmp_path):
    """The same two entries, with the default where it belongs."""
    _write_manifest(
        tmp_path,
        "keys:\n"
        "  alpha:\n"
        "    evidence: 'alpha'\n"
        "    default: {}\n"
        "  # an ordinary paragraph about the block below\n"
        "  beta:\n"
        "    evidence: 'beta'\n"
        "    default: {}\n",
    )

    guard = make_guard(root=tmp_path)
    guard.check_manifest_layout()
    assert modes(guard) == []


def test_a_missing_manifest_file_goes_red(tmp_path):
    """The guard executes that ledger, so its absence is a fault, not a skip."""
    guard = make_guard(root=tmp_path)
    guard.check_manifest_layout()
    assert "layout" in modes(guard)


def test_every_default_line_sits_inside_its_entry():
    """The live ledger carries no stranded default line."""
    guard = make_guard()
    guard.check_manifest_layout()
    assert guard.result.ok, details(guard)


def test_a_stale_union_size_goes_red():
    """The recorded union size is an assertion, so a wrong one has to fail.

    While it was a note, two branches could each re-derive the count against a
    different base and the merged figure agreed with neither — a number a
    reader takes for a fact and nothing checks.
    """

    def leave_the_counter_behind(manifest):
        actual = len(make_guard().union())
        manifest["render_contexts"]["expected_union_size"] = actual + 1

    guard = make_guard(leave_the_counter_behind)
    guard.check_union_size()
    assert "union-size" in modes(guard)
    assert str(len(guard.union())) in details(guard), "the failure must print what to record"


def test_a_missing_union_size_goes_red():
    """An assertion with an opt-out is the informational note under a new name."""

    def drop_the_counter(manifest):
        manifest["render_contexts"].pop("expected_union_size", None)

    guard = make_guard(drop_the_counter)
    guard.check_union_size()
    assert "union-size" in modes(guard)
    assert str(len(guard.union())) in details(guard)


# ── the keys a deployment's applications project ─────────────────────────

APPLICATION_ROOT = "tests/config/application_deployment"


def test_a_projected_key_with_no_row_goes_red():
    def drop_the_row(manifest):
        del manifest["keys"]["apps.<app>.tools.read"]

    guard = make_guard(drop_the_row)
    guard.check_unmapped_keys()

    assert modes(guard) == ["unmapped-key"]
    assert "apps.<app>.tools.read" in details(guard)
    assert guard_module.APPLICATION_SOURCE in details(guard)


def test_a_family_row_nothing_projects_goes_red():
    def invent_a_leaf(manifest):
        manifest["keys"]["services.<app-container>.invented"] = {
            "covered-by": "services.<app-container>",
            "default": "n/a",
        }

    guard = make_guard(invent_a_leaf)
    guard.check_phantom_keys()
    assert modes(guard) == ["phantom-key"]
    assert "services.<app-container>.invented" in details(guard)


def test_a_projected_row_still_flagged_unrendered_goes_red():
    def flag_it(manifest):
        manifest["keys"]["claude_code.servers.<server>.writes"]["rendered"] = False

    guard = make_guard(flag_it)
    guard.check_phantom_keys()
    assert modes(guard) == ["phantom-key"]
    assert "marked rendered: false" in details(guard)


def test_a_doctored_app_yml_is_a_different_render(tmp_path):
    """The render's input is the deployment's files, not only the render it starts from."""
    make_guard().union()  # the fixture's own render is now held for the process

    copied = tmp_path / "deployment"
    shutil.copytree(REPO_ROOT / APPLICATION_ROOT, copied)
    app_yml = copied / "apps" / "gauge" / "app.yml"
    app = yaml.safe_load(app_yml.read_text())
    del app["tools"]["approval"]
    app_yml.write_text(yaml.safe_dump(app))

    def point_at_the_copy(manifest):
        manifest["render_contexts"]["application_deployment"]["root"] = str(copied)

    guard = make_guard(point_at_the_copy)
    guard.check_phantom_keys()
    assert "phantom-key" in modes(guard)
    assert "apps.<app>.approval.<tool>.prompt" in details(guard)


def test_the_family_spelling_replaces_instance_names_only():
    families = MANIFEST["render_contexts"]["application_deployment"]["families"]
    spell = guard_module.family_spelling

    assert spell("apps.gauge.approval.gauge_set.bind.state_fields", families) == (
        "apps.<app>.approval.<tool>.bind.state_fields"
    )
    assert spell("services.gauge.roster_grant.panel_id", families) == (
        "services.<app-container>.roster_grant.panel_id"
    )
    assert spell("web.panels.gauge.url", families) == "web.panels.<app-panel>.url"
    assert spell("claude_code.servers.gauge.writes", families) == (
        "claude_code.servers.<server>.writes"
    )
    assert spell("web.panels", families) == "web.panels"
    assert spell("dispatch.denied_app_tools", families) == "dispatch.denied_app_tools"


def _render_one_provider(guard: Any, block: dict[str, Any]) -> None:
    guard._rendered = {"framework": [{"api": {"providers": {"gw": block}}}]}


def test_a_default_model_the_provider_does_not_list_goes_red():
    guard = make_guard()
    _render_one_provider(
        guard, {"base_url": "https://gw/v1", "default_model": "m-2", "models": ["m-1"]}
    )
    guard.check_provider_shape()
    assert "provider-shape" in modes(guard)
    assert "m-2" in details(guard)


def test_a_models_map_instead_of_a_list_goes_red():
    guard = make_guard()
    _render_one_provider(
        guard, {"base_url": "https://gw/v1", "default_model": "m-1", "models": {"haiku": "m-1"}}
    )
    guard.check_provider_shape()
    assert "provider-shape" in modes(guard)


def test_a_well_shaped_provider_passes():
    guard = make_guard()
    _render_one_provider(
        guard, {"base_url": "https://gw/v1", "default_model": "m-1", "models": ["m-1"]}
    )
    guard.check_provider_shape()
    assert "provider-shape" not in modes(guard)


# ── back-test: behind a flag, needs git history ──────────────────────────


def _baseline_commit() -> str:
    return MANIFEST["scan_rules"]["back_test_baseline"]["commit"]


def _baseline_reachable() -> bool:
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{_baseline_commit()}^{{commit}}"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
        timeout=60,
    )
    return proc.returncode == 0


needs_baseline = pytest.mark.skipif(
    not _baseline_reachable(),
    reason="merge-base commit unavailable (shallow clone); the back-test needs history",
)


@pytest.mark.slow
@needs_baseline
def test_back_test_confirms_every_orphan_regex_is_falsifiable():
    guard = make_guard()
    guard.back_test(_baseline_commit())
    assert guard.result.ok, details(guard)


@pytest.mark.slow
@needs_baseline
def test_back_test_catches_a_regex_that_cannot_fail():
    """Zero matches on both sides is a green light wired to nothing."""

    def wire_it_to_nothing(manifest):
        # Only this site, and no absent paths: the real ones are
        # test_back_test_confirms_every_orphan_regex_is_falsifiable's.
        manifest["orphan_sites"] = {
            "facility_name": [
                {"root": "src/osprey/templates", "regex": "zzz_never_existed_anywhere"}
            ]
        }
        manifest["absent_paths"] = []

    guard = make_guard(wire_it_to_nothing)
    guard.back_test(_baseline_commit())
    assert modes(guard) == ["back-test"]
    assert "orphan regex for facility_name" in details(guard)
    assert "cannot fail" in details(guard)


@pytest.mark.slow
@needs_baseline
def test_back_test_sums_hits_across_roots_newer_than_the_baseline():
    """A root absent at the baseline reads as zero base hits, not an error —
    and summing across roots must not mask a regex that cannot fail anywhere.

    The falsifiability of the real multi-root site (applications) is proved by
    ``test_back_test_confirms_every_orphan_regex_is_falsifiable`` over the
    unmodified manifest.
    """

    def cannot_fail_under_either_root(manifest):
        # Only this site, and no absent paths, as in
        # test_back_test_catches_a_regex_that_cannot_fail.
        manifest["orphan_sites"] = {
            "synthetic": [
                {
                    "root": [
                        "src/osprey/templates",
                        "packages/osprey-connectors/src/osprey_connectors",
                    ],
                    "regex": "zzz_never_existed_anywhere",
                    "why": "negative control",
                }
            ]
        }
        manifest["absent_paths"] = []

    guard = make_guard(cannot_fail_under_either_root)
    guard.back_test(_baseline_commit())
    assert modes(guard) == ["back-test"]
    assert "orphan regex for synthetic" in details(guard)
    assert "cannot fail" in details(guard)


# ── the apps context ─────────────────────────────────────────────────────

#: Keys no root preset states and every app does, so their only writer is the
#: apps context.
APP_ONLY_KEYS = (
    "claude_code.servers.python",
    "claude_code.servers.python.enabled",
    "claude_code.servers.osprey_facility_knowledge",
    "claude_code.servers.osprey_facility_knowledge.enabled",
    "web.control_target_picker",
)


def test_the_shared_context_composes_every_bundled_shared_login():
    shared = {"channel-finder", "knowledge", "logbook"}

    guard = make_guard()
    assert set(guard.resolved_apps()) == shared
    rendered = guard.rendered()
    for name in shared:
        assert name in rendered, f"{name} is not a union source under its own name"


@pytest.mark.parametrize("key", APP_ONLY_KEYS)
def test_an_app_only_key_has_its_writer_in_the_apps_context(key: str):
    union = make_guard().union()
    apps = set(make_guard().resolved_apps())
    assert union.get(key), f"{key} is not in the union"
    assert union[key] <= apps, f"{key} is expected from the apps alone, got {union[key]}"


def test_dropping_the_apps_context_strands_the_app_only_keys():
    def drop_the_apps(manifest):
        manifest["render_contexts"]["shared"] = []

    guard = make_guard(drop_the_apps)
    guard.check_phantom_keys()
    assert "phantom-key" in modes(guard)
    text = details(guard)
    for key in APP_ONLY_KEYS:
        assert f"{key} is in the manifest but nothing renders it" in text


def test_an_app_renders_as_the_host_with_the_app_over_it():
    """Host framework render + host config + app config, as a build writes it."""
    guard = make_guard()
    cfg = guard.render_one("channel-finder")
    # The app's own field decides the derived pipeline mode, not the host's.
    assert cfg["channel_finder"]["pipeline_mode"] == "hierarchical"
    assert guard.render_one("demo")["channel_finder"]["pipeline_mode"] == "graph"
    # A host fact survives; the app's switch wins; the write boundary is pinned.
    assert cfg["approval"]["enabled"] is True
    assert cfg["claude_code"]["servers"]["python"]["enabled"] is False
    assert cfg["control_system"]["writes"] == "never"
    assert "writes_enabled" not in cfg["control_system"]


def test_parity_expects_the_root_presets_alone():
    """An app lacking an all-templates key is not a parity failure; a root is.

    ``hooks.debug`` is marked all-templates and reaches every app through the
    host, so one app's composed config is doctored to lose it.
    """
    assert MANIFEST["keys"]["hooks.debug"].get("all-templates")

    app_drops_it = make_guard()
    del app_drops_it.resolved_apps()["logbook"][1]["hooks"]["debug"]
    assert "logbook" not in app_drops_it.union()["hooks.debug"]
    app_drops_it.check_parity()
    assert app_drops_it.result.ok, details(app_drops_it)

    root_drops_it = make_guard()
    rendered = root_drops_it.rendered()
    del rendered["hello-world"][0]["hooks"]["debug"]
    root_drops_it.check_parity()
    assert "parity" in modes(root_drops_it)
    assert "absent from ['hello-world']" in details(root_drops_it)


def test_an_app_host_outside_the_root_presets_is_refused():
    def host_an_app(manifest):
        manifest["render_contexts"]["host"] = f"{guard_module.PRESET_DIR}/tiers/logbook.yml"

    with pytest.raises(ValueError, match="render_contexts.host"):
        make_guard(host_an_app).resolved_apps()


# ── failure mode 12: path decisions ──────────────────────────────────────


def test_every_path_valued_key_carries_a_path_decision():
    """The live manifest decides every key that may name a path, and its
    ``path: protect`` set is the build's protected-path table, both ways."""
    guard = make_guard()
    guard.check_path_decisions()
    assert guard.result.ok, details(guard)


@pytest.mark.parametrize(
    ("segment", "token"),
    [
        ("ca_name_servers", "ca"),
        ("cache_dir", "dir"),
        ("max_file_mb", "file"),
        ("parameter_schemas_env", "schemas"),
        ("plugins", "plugins"),
        ("corpora", "corpora"),
        ("search_modules", "modules"),
        ("capacity", None),
        ("directory_name", None),
        ("profile", None),
    ],
)
def test_a_path_token_is_a_whole_word_of_the_last_segment(segment: str, token: str | None):
    assert guard_module.path_token(f"some.block.{segment}") == token
    assert guard_module.path_token(f"{segment}.enabled") is None, "only the last segment counts"


def drop_path_decision(key: str) -> Mutation:
    def drop(manifest: dict[str, Any]) -> None:
        manifest["keys"][key].pop("path")

    return drop


def set_path_decision(key: str, decision: Any) -> Mutation:
    def mark(manifest: dict[str, Any]) -> None:
        manifest["keys"][key]["path"] = decision

    return mark


def test_a_key_named_like_a_path_without_a_decision_goes_red():
    guard = make_guard(drop_path_decision("screen_capture.output_dir"))
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    text = details(guard)
    assert "screen_capture.output_dir" in text
    assert "'dir'" in text
    assert "path: protect" in text and "exempt" in text, "the failure must say what to decide"


def test_a_path_shaped_default_without_a_decision_goes_red():
    def default_to_a_file(manifest):
        manifest["keys"]["cli.theme"]["default"] = "themes/dark.json"

    guard = make_guard(default_to_a_file)
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    assert "cli.theme has a path-shaped default" in details(guard)


def test_a_path_shaped_preset_value_without_a_decision_goes_red():
    clean = make_guard()
    clean.check_path_decisions()
    assert clean.result.ok, details(clean)

    guard = make_guard()
    set_stated(guard, "hello-world", "system.timezone", "./zones/local.tz")
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    text = details(guard)
    assert "system.timezone" in text
    assert "hello-world" in text


def test_a_url_or_a_word_is_not_path_shaped():
    """The value rule never selects a URL, ``n/a`` or prose."""
    for value in ("https://example.org/a/b.json", "n/a", "see the docs/a.md file", "local"):
        guard = make_guard()
        set_stated(guard, "hello-world", "system.timezone", value)
        guard.check_path_decisions()
        assert guard.result.ok, f"{value!r}: {details(guard)}"


def test_a_protected_key_losing_its_mark_goes_red():
    guard = make_guard(drop_path_decision("images.site_ca"))
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    text = details(guard)
    assert "images.site_ca is in the build's protected-path table" in text
    assert "the build protects images.site_ca but no manifest entry" in text


def test_a_key_the_build_protects_marked_exempt_goes_red():
    guard = make_guard(set_path_decision("images.site_ca", {"exempt": "not-a-path"}))
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    assert "images.site_ca is exempt (not-a-path) but the build protects it" in details(guard)


def test_a_protect_mark_the_build_does_not_act_on_goes_red():
    guard = make_guard(set_path_decision("screen_capture.output_dir", "protect"))
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    assert (
        "screen_capture.output_dir is marked `path: protect` but the build protects no such key"
        in (details(guard))
    )


def test_a_family_placeholder_does_not_stand_for_a_stated_service():
    """``services.<app-container>.path`` is derived from ``apps/``; the build's
    ``services.<name>.path`` row reads stated services, so a protect mark on the
    family row is a protection the build does not give."""
    guard = make_guard(set_path_decision("services.<app-container>.path", "protect"))
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    assert "services.<app-container>.path is marked `path: protect`" in details(guard)


def test_a_build_row_with_no_manifest_entry_goes_red():
    def forget_the_row(manifest):
        del manifest["keys"]["bluesky.plan_module"]

    guard = make_guard(forget_the_row)
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    assert "the build protects bluesky.plan_module but no manifest entry" in details(guard)


@pytest.mark.parametrize(
    "decision",
    ["protected", "exempt", {"exempt": ""}, {"exempt": "  "}, {"exempt": "x", "why": "y"}, None],
    ids=["misspelled", "bare-exempt", "empty-reason", "blank-reason", "extra-field", "null"],
)
def test_a_malformed_path_decision_goes_red(decision: Any):
    guard = make_guard(set_path_decision("screen_capture.output_dir", decision))
    guard.check_path_decisions()
    assert "path-decision" in modes(guard)
    assert "screen_capture.output_dir" in details(guard)
