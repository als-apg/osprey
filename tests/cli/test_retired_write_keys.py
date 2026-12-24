"""The retired write-posture keys are refused at the single parse point.

``control_system.writes_enabled`` and every
``control_system.connector.<type>.writes_enabled`` are refused, naming the tier
line to write in their place, ``control_system.writes: allowed | never``, by one
rule (:func:`retired_write_answer`): ``allowed`` when any retired leaf is a literal
``True``, else ``never``. The oracle for that rule is the retired-leaf reader
of the section the render would write from the raw document. A silent
document is untouched, and a document spelling both the retired keys and the
tier key is refused as such.
"""

from __future__ import annotations

import copy
import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml

from osprey.cli import build_profile_document as doc
from osprey.cli.build_profile_archiver import _expand_dotted
from osprey.cli.build_profile_document import (
    _parse_profile_document,
    _read_profile_document,
    refuse_retired_write_keys,
    retired_write_answer,
)
from osprey.cli.build_profile_merge import _deep_merge, _resolve_extends
from osprey.cli.build_profile_presets import _presets_dir
from osprey.utils.config_writer import config_update_fields
from osprey_connectors.errors import BuildProfileError
from osprey_connectors.types import tier_writes


def _parse(text: str, source: str = "profile.yml"):
    return _parse_profile_document(textwrap.dedent(text), source)


def _render(config: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """What the build writes for *config*: each key applied in order, as the render does."""
    target = tmp_path / f"render-{len(list(tmp_path.glob('render-*')))}.yml"
    target.write_text("{}\n", encoding="utf-8")
    config_update_fields(target, config)
    return yaml.safe_load(target.read_text(encoding="utf-8")) or {}


def _section(config: dict[str, Any], tmp_path: Path) -> Any:
    return _render(config, tmp_path).get("control_system")


def _retired_leaves_in(section: Any) -> list[str]:
    if not isinstance(section, dict):
        return []
    found = ["writes_enabled"] if "writes_enabled" in section else []
    connector = section.get("connector")
    if isinstance(connector, dict):
        found += [
            f"connector.{name}.writes_enabled"
            for name, block in connector.items()
            if isinstance(block, dict) and "writes_enabled" in block
        ]
    return found


# ── the case table ───────────────────────────────────────────────────────────

# (id, config mapping, expected tier). The expected value is PR-3's rule read by
# hand off the row; the test also checks it against `tier_writes` of the render.
CASES: list[tuple[str, dict[str, Any], str]] = [
    ("flat-true-dotted", {"control_system.writes_enabled": True}, "allowed"),
    ("flat-true-nested", {"control_system": {"writes_enabled": True}}, "allowed"),
    ("flat-false-dotted", {"control_system.writes_enabled": False}, "never"),
    ("flat-false-nested", {"control_system": {"type": "epics", "writes_enabled": False}}, "never"),
    ("flat-quoted-true", {"control_system.writes_enabled": "true"}, "never"),
    ("flat-one", {"control_system.writes_enabled": 1}, "never"),
    ("flat-null", {"control_system.writes_enabled": None}, "never"),
    (
        "type-true-dotted",
        {"control_system.connector.virtual_accelerator.writes_enabled": True},
        "allowed",
    ),
    ("type-false-dotted", {"control_system.connector.epics.writes_enabled": False}, "never"),
    (
        "type-true-nested",
        {"control_system": {"connector": {"virtual_accelerator": {"writes_enabled": True}}}},
        "allowed",
    ),
    (
        "type-true-partly-nested",
        {"control_system.connector": {"virtual_accelerator": {"writes_enabled": True, "port": 1}}},
        "allowed",
    ),
    (
        "flat-false-type-true-dotted",
        {
            "control_system.writes_enabled": False,
            "control_system.connector.epics.writes_enabled": False,
            "control_system.connector.virtual_accelerator.writes_enabled": True,
        },
        "allowed",
    ),
    (
        "flat-true-type-false-nested",
        {
            "control_system": {
                "writes_enabled": True,
                "connector": {"epics": {"writes_enabled": False}},
            }
        },
        "allowed",
    ),
    (
        "flat-false-type-false-nested",
        {
            "control_system": {
                "writes_enabled": False,
                "connector": {"epics": {"writes_enabled": False}, "va": {"writes_enabled": None}},
            }
        },
        "never",
    ),
    (
        "mixed-spelling-flat-dotted-type-nested",
        {
            "control_system.writes_enabled": False,
            "control_system": {"connector": {"va": {"writes_enabled": True}}},
        },
        "allowed",
    ),
    (
        "mixed-spelling-flat-nested-type-dotted",
        {
            "control_system": {"type": "epics", "writes_enabled": False},
            "control_system.connector.epics.writes_enabled": True,
        },
        "allowed",
    ),
    (
        "mixed-spelling-cs-nested-connector-dotted",
        {"control_system": {"connector.va.writes_enabled": True, "writes_enabled": False}},
        "allowed",
    ),
    (
        "flat-spelled-twice-last-wins",
        {"control_system.writes_enabled": True, "control_system": {"writes_enabled": False}},
        "never",
    ),
    # A nested block after a dotted flat leaf: every spelling is read together.
    (
        "flat-dotted-before-nested-block",
        {"control_system.writes_enabled": True, "control_system": {"type": "epics"}},
        "allowed",
    ),
    # BE-5: a dotted custom connector type is ONE key of the connector table.
    (
        "dotted-type-mapping-armed-under-flat-false",
        {
            "control_system.writes_enabled": False,
            "control_system": {"connector": {"mypkg.Mod": {"writes_enabled": True}}},
        },
        "allowed",
    ),
    (
        "dotted-type-mapping-unarmed-under-flat-false",
        {
            "control_system.writes_enabled": False,
            "control_system": {"connector": {"mypkg.Mod": {"writes_enabled": False}}},
        },
        "never",
    ),
    (
        "dotted-type-in-connector-value-armed",
        {
            "control_system.writes_enabled": False,
            "control_system.connector": {"mypkg.Mod": {"writes_enabled": True}},
        },
        "allowed",
    ),
    # A dotted KEY running through the connector table is split all the way by
    # the render: `mypkg` is the type and `Mod.writes_enabled` arms nothing.
    (
        "dotted-key-through-dotted-type-is-no-type-leaf",
        {
            "control_system.writes_enabled": False,
            "control_system.connector.mypkg.Mod.writes_enabled": True,
        },
        "never",
    ),
]


def _expanded_section(config: dict[str, Any]) -> Any:
    """``control_system`` as every spelling of *config* addresses it (dotted keys folded in)."""
    return _expand_dotted(config).get("control_system")


def _has_dotted_connector_type(config: dict[str, Any]) -> bool:
    """Whether a row spells the dotted custom connector type ``mypkg.Mod``."""
    return "mypkg" in repr(config)


@pytest.mark.parametrize(("config", "expected"), [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_every_retired_document_is_refused_and_answers_as_its_tier(config, expected):
    raw = {"config": copy.deepcopy(config)}
    # The oracle: PR-3's rule, read by hand off the row, and what the migration's
    # own retired-leaf reader makes of the expanded nested section (the run-time
    # `tier_writes` no longer reads the retired leaves: an unrebuilt render is
    # `never`). `_expand_dotted` splits a dotted connector type, which the
    # retired reader never does (BE-5), so those rows rest on the hand-read
    # value alone.
    if not _has_dotted_connector_type(config):
        assert doc._retired_tier(_expanded_section(config)) == expected
    assert retired_write_answer(config) == expected

    with pytest.raises(BuildProfileError) as refused:
        refuse_retired_write_keys(raw, "profile.yml")
    message = str(refused.value)
    assert message.startswith("profile.yml: `control_system.")
    assert "`control_system.writes: never | asked | allowed`" in message
    assert message.endswith(f"`control_system.writes: {expected}`.")
    assert raw == {"config": config}


def test_retired_write_answer_is_pure_and_none_for_a_silent_mapping():
    config = {"control_system.writes_enabled": True}
    before = copy.deepcopy(config)
    assert retired_write_answer(config) == "allowed"
    assert config == before
    assert retired_write_answer({"control_system": {"type": "epics"}}) is None
    assert retired_write_answer({}) is None
    assert retired_write_answer(None) is None
    # The tier key is not a retired leaf.
    assert retired_write_answer({"control_system.writes": "allowed"}) is None


#: The previous release's shipped tier documents, which still spell the retired
#: keys, and the bundled login that succeeds each one.
_PREVIOUS_TIER_LAYERS = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "previous_release_repo"
    / "personas"  # retired-spelling
)
_SUCCESSORS = {
    "admin": "tiers/admin.yml",
    "readwrite": "tiers/readwrite.yml",
    "readonly": "tiers/readonly.yml",
    "knowledge": "tiers/knowledge.yml",
    "logbook": "tiers/logbook.yml",
}
#: The successors that are shared logins, sealed ``never``.
_SHARED_SUCCESSORS = ("knowledge", "logbook")

#: The one successor that deliberately states a lower ceiling than its retired
#: predecessor reads as: the read-write tier ships `asked` (FR4), so its logins
#: keep today's prompts, while an un-edited `writes_enabled: true` reads as
#: the top word, `allowed`. Every other successor states the predecessor's word.
_LOWERED_SUCCESSORS = {"readwrite": "asked"}


def test_every_previous_release_document_is_refused_and_its_successor_states_its_answer(
    tmp_path,
):
    """Every shipped document spelling the old keys is refused, and the bundled
    document that succeeds it states the answer the old render gave in the new key."""
    presets = _presets_dir()
    checked = 0
    for stem, successor in sorted(_SUCCESSORS.items()):
        path = _PREVIOUS_TIER_LAYERS / f"{stem}.yml"
        old = yaml.safe_load(path.read_text(encoding="utf-8"))
        answer = retired_write_answer(old["config"])
        assert answer is not None, path
        assert answer == doc._retired_tier(_expanded_section(old["config"])), path
        with pytest.raises(
            BuildProfileError, match="control_system.writes_enabled|connector.va.writes_enabled"
        ):
            _read_profile_document(path)

        new_path = presets / successor
        new = yaml.safe_load(new_path.read_text(encoding="utf-8"))
        assert retired_write_answer(new["config"]) is None, new_path
        successor_answer = _LOWERED_SUCCESSORS.get(stem, answer)
        if stem in _LOWERED_SUCCESSORS:
            assert answer == "allowed", path
        assert new["config"]["control_system.writes"] == successor_answer, new_path
        if stem in _SHARED_SUCCESSORS:
            assert answer == "never", new_path
        new_rendered = _section(_read_profile_document(new_path)["config"], tmp_path)
        assert new_rendered["writes"] == successor_answer, new_path
        assert _retired_leaves_in(new_rendered) == [], new_path
        checked += 1
    assert checked == len(_SUCCESSORS)


def test_every_bundled_preset_agrees_with_tier_writes_of_its_raw_render(tmp_path):
    """No shipped document spells a retired leaf; each states the tier key, and
    its render agrees with ``tier_writes`` of the raw document."""
    checked = 0
    for path in sorted(_presets_dir().rglob("*.yml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("config"), dict):
            continue
        assert retired_write_answer(raw["config"]) is None, path
        assert raw["config"].get("control_system.writes") in ("allowed", "asked", "never"), path
        rendered = _section(_read_profile_document(path)["config"], tmp_path)
        if path.parent.name == "apps":
            assert rendered["writes"] == "never", path
        assert rendered["writes"] == tier_writes(_expanded_section(raw["config"])), path
        assert _retired_leaves_in(rendered) == [], path
        checked += 1
    assert checked > 0


# ── scope: silent documents ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "name: x\n",
        "config:\n  control_system.type: epics\n",
        "config:\n  control_system:\n    connector:\n      epics: {port: 1}\n",
        "config:\n  control_system.writes: never\n",
        "config: not-a-mapping\n",
    ],
)
def test_a_silent_document_is_untouched(text, tmp_path):
    path = tmp_path / "profile.yml"
    path.write_text(text, encoding="utf-8")
    assert _read_profile_document(path) == yaml.safe_load(text)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


_ALLOWED_ROOT = """\
    name: root
    config:
      control_system.type: epics
      control_system.writes: allowed
"""


@pytest.mark.parametrize(
    ("rel", "text"),
    [
        ("tiers/silent.yml", "config:\n  system.timezone: UTC\n"),
        ("overlay.yml", "config:\n  system.timezone: UTC\n"),
        ("tiers/empty.yml", "name: t\n"),
    ],
)
def test_a_silent_layer_under_an_allowed_root_stays_allowed(rel, text, tmp_path):
    root = _read_profile_document(_write(tmp_path / "profile.yml", _ALLOWED_ROOT))
    layer = _read_profile_document(_write(tmp_path / rel, text))
    merged = _deep_merge(root, layer)
    assert _section(merged["config"], tmp_path)["writes"] == "allowed"


def test_a_silent_extends_child_under_an_allowed_root_stays_allowed(tmp_path):
    _write(tmp_path / "base.yml", _ALLOWED_ROOT)
    child_path = _write(
        tmp_path / "child" / "profile.yml",
        "extends: ../base.yml\nconfig:\n  system.timezone: UTC\n",
    )
    child = _read_profile_document(child_path)
    resolved = _resolve_extends(child, child_path.resolve())
    assert _section(resolved["config"], tmp_path)["writes"] == "allowed"


# ── shared logins ────────────────────────────────────────────────────────────


def _shared_login(tmp_path: Path, text: str) -> Path:
    """A repo whose ``shared:`` names ``tiers/logbook.yml``, a `lists: own` login."""
    _write(
        tmp_path / "profile.yml",
        "name: Facility\nconfig:\n  modules.web_terminals.shared: [logbook]\n",
    )
    return _write(tmp_path / "tiers" / "logbook.yml", "name: Logbook\nlists: own\n" + text)


def _render_shared(path: Path) -> dict[str, Any]:
    from osprey.cli.build_profile_merge import resolve_profile_document

    return resolve_profile_document(_read_profile_document(path), path, warn=False).raw


@pytest.mark.parametrize(
    "text",
    [
        "config:\n  control_system.writes_enabled: true\n",
        "config:\n  control_system.writes_enabled: false\n",
        "config:\n  control_system.connector.va.writes_enabled: true\n",
        "config:\n  control_system:\n    writes_enabled: true\n",
    ],
)
def test_a_shared_login_spelling_a_retired_key_is_refused(text, tmp_path):
    with pytest.raises(
        BuildProfileError, match="control_system.writes_enabled|connector.va.writes_enabled"
    ):
        _render_shared(_shared_login(tmp_path, text))


def test_a_shared_login_authoring_allowed_is_refused_naming_shared(tmp_path):
    path = _shared_login(tmp_path, "config:\n  control_system.writes: allowed\n")
    with pytest.raises(BuildProfileError, match="modules.web_terminals.shared"):
        _render_shared(path)


# ── refused wherever the file lives ──────────────────────────────────────────


@pytest.mark.parametrize("rel", ["profile.yml", "apps/repo/profile.yml", "tiers/rw.yml"])
def test_a_retired_key_is_refused_wherever_its_file_lives(rel, tmp_path):
    path = _write(tmp_path / rel, "config:\n  control_system.connector.va.writes_enabled: true\n")
    with pytest.raises(BuildProfileError, match="connector.va.writes_enabled"):
        _read_profile_document(path)


# ── mixed spellings are refused ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("config", "fix"),
    [
        (
            "  control_system.writes_enabled: true\n  control_system.writes: allowed\n",
            "; delete `control_system.writes_enabled`.",
        ),
        (
            "  control_system:\n    writes_enabled: false\n    writes: never\n",
            "; delete `control_system.writes_enabled`.",
        ),
        (
            "  control_system.writes: never\n  control_system:\n    writes_enabled: true\n",
            "delete `control_system.writes_enabled` and keep `control_system.writes` set to the "
            "value you mean",
        ),
        (
            "  control_system.connector.va.writes_enabled: true\n  control_system:\n"
            "    writes: never\n",
            "delete `control_system.connector.va.writes_enabled` and keep "
            "`control_system.writes` set to the value you mean",
        ),
        (
            "  control_system:\n    connector:\n      va: {writes_enabled: false}\n"
            "  control_system.writes: never\n",
            "; delete `control_system.connector.va.writes_enabled`.",
        ),
    ],
    ids=["agree-dotted", "agree-nested", "disagree", "disagree-per-type", "agree-per-type"],
)
def test_a_document_spelling_both_keys_is_refused_naming_the_source(config, fix, tmp_path):
    """Every refusal names the retired line to delete."""
    path = _write(tmp_path / "profile.yml", "config:\n" + config)
    with pytest.raises(BuildProfileError) as excinfo:
        _read_profile_document(path, "my-profile.yml")
    message = str(excinfo.value)
    assert message.startswith("my-profile.yml: ")
    assert "writes_enabled" in message
    assert fix in message
