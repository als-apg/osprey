"""The entries that take the removed provider ``amsc-i2`` out of a deployment.

The step deletes the block the 2026.11 releases wrote into ``providers.yml`` when
no profile document names the provider. The guided entry names what is left: each
use, a block that stayed, and each old model name a build or a login still asks the
provider for. The build's own readers say which base a document extends, what a
build and a login resolve to, and that the catalog that is left still loads.
"""

from __future__ import annotations

import itertools
import re
import tarfile
from pathlib import Path

import pytest
import yaml

from osprey.cli.build_profile_load import load_profile
from osprey.cli.build_profile_merge import resolve_profile_document
from osprey.cli.build_profile_presets import list_presets
from osprey.models.spend_attribution import gateway_for
from osprey.profiles.providers import load_provider_catalog
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_connectors.errors import BuildProfileError
from osprey_facility.ledger import load_entry_function, load_ledger, verify_examples
from tests.upgrade.entry_steps import apply_step, git_repository, write_file, write_files

STEP = DEPLOYMENT_ENTRIES / "042-amsc-i2-stock-block"
BY_HAND = DEPLOYMENT_ENTRIES / "043-amsc-i2-to-amsc-mag"
SNAPSHOTS = sorted((Path(__file__).parent / "fixtures" / "from_2026_11").glob("*.tar.gz"))

STOCK = """\
  amsc-i2:
    api_key: ${AMSC_I2_API_KEY}
    base_url: https://api.i2-core.american-science-cloud.org/v1
    default_model: claude-sonnet
    models:
      - claude-haiku
      - claude-sonnet
      - claude-opus
"""
OTHER = """\
  stanford:
    api_key: ${STANFORD_API_KEY}
    base_url: https://aiapi-prod.stanford.edu/v1
    default_model: gpt-4o
    models: [gpt-4o]
"""
CATALOG = f"providers:\n{STOCK}{OTHER}"
WITHOUT = f"providers:\n{OTHER}"

plan = load_entry_function(STEP / "step.py", "plan")
remaining = load_entry_function(BY_HAND / "check.py", "remaining")


def _lay(root: Path, files: dict[str, str]) -> Path:
    """A deployment with the stock catalog and *files*; ``profile.yml`` names no provider."""
    return write_files(root, {"providers.yml": CATALOG, "profile.yml": "name: x\n", **files})


def _build(root: Path, variant: str | None = None) -> dict:
    """The profile the build of *root* under *variant* resolves to."""
    profile = root / "profile.yml"
    overlays = [root / "profiles" / f"{variant}.yml"] if variant else []
    return resolve_profile_document(
        yaml.safe_load(profile.read_text(encoding="utf-8")),
        profile,
        warn=False,
        root_overlays=[yaml.safe_load(path.read_text(encoding="utf-8")) for path in overlays],
    ).raw


def test_the_step_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == STEP]
    assert (entry.format, entry.kind) == (42, "automatic")
    assert verify_examples(entry) == []


@pytest.mark.parametrize("archive", SNAPSHOTS, ids=lambda path: path.name)
def test_the_block_a_release_wrote_goes_and_every_other_byte_stays(
    archive: Path, tmp_path: Path
) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path, filter="data")
    catalog = tmp_path / "providers.yml"
    before = catalog.read_text(encoding="utf-8")
    assert before.count(STOCK) == 1
    assert apply_step(plan, tmp_path) == ["providers.yml"]
    assert catalog.read_text(encoding="utf-8") == before.replace(STOCK, "")
    assert "amsc-i2" not in load_provider_catalog(tmp_path).entries
    assert remaining(tmp_path) == []


# --- what is a use -----------------------------------------------------------

_USES = {
    "provider": "provider: amsc-i2\n",
    "quoted": 'provider: "amsc-i2"\n',
    "subagent": ("config:\n  channel_finder.pipelines.in_context.subagent_provider: amsc-i2\n"),
    "nested": "config:\n  ariel:\n    reasoning:\n      provider: amsc-i2\n",
    "any-key": "x-notes:\n  - [one, {of: ours, is: amsc-i2}]\n",
}


@pytest.mark.parametrize("use", _USES.values(), ids=_USES)
@pytest.mark.parametrize(
    "holder",
    [
        "profile.yml",
        "tiers/ops.yml",
        "tiers/ops.yaml",
        "profiles/lab.yml",
        "bases/site.yml",
        "bases/deeper.yml",
        "bases/lab.yml",
    ],
)
def test_a_use_in_any_profile_document_keeps_the_block(
    tmp_path: Path, holder: str, use: str
) -> None:
    files = {
        "profile.yml": "extends: bases/site.yml\n",
        "tiers/ops.yml": "name: ops\n",
        "tiers/ops.yaml": "name: ops\n",
        "profiles/lab.yml": "extends: bases/lab.yml\n",
        "bases/site.yml": "extends: deeper.yml\n",
        "bases/deeper.yml": "name: deeper\n",
        "bases/lab.yml": "name: lab\n",
    }
    assert apply_step(plan, _lay(tmp_path / "unused", files)) == ["providers.yml"]
    files[holder] += use
    assert plan(_lay(tmp_path / "used", files)) == {}


def test_a_use_another_document_overrides_still_counts(tmp_path: Path) -> None:
    files = {
        "profile.yml": "extends: base.yml\nprovider: anthropic\n",
        "base.yml": "provider: amsc-i2\n",
    }
    assert _build(_lay(tmp_path, files))["provider"] == "anthropic"
    assert plan(tmp_path) == {}


@pytest.mark.parametrize(
    "text",
    [
        "# provider: amsc-i2\nname: x\n",
        "name: our amsc-i2 assistant\n",
        "name: amsc-i2x\n",
        "amsc-i2: our note\n",
    ],
    ids=["comment", "sentence", "longer", "key"],
)
def test_the_name_inside_something_else_is_no_use(tmp_path: Path, text: str) -> None:
    assert apply_step(plan, _lay(tmp_path, {"profile.yml": text})) == ["providers.yml"]


def test_a_file_no_build_reads_holds_no_use(tmp_path: Path) -> None:
    use = "provider: amsc-i2\n"
    files = {"notes/old.yml": use, "profiles/lab.yaml": use, "tiers/.ops.yml": use}
    assert apply_step(plan, _lay(tmp_path, files)) == ["providers.yml"]


# --- which block -------------------------------------------------------------


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        ("claude-sonnet\n    models", "claude-opus\n    models"),
        ("${AMSC_I2_API_KEY}", "${OUR_KEY}"),
        ("      - claude-haiku\n", ""),
        ("    models:\n", "    health_model: claude-haiku\n    models:\n"),
    ],
    ids=["model", "key", "fewer-models", "one-key-more"],
)
def test_an_edited_block_stays(tmp_path: Path, ours: str, theirs: str) -> None:
    assert STOCK.count(ours) == 1
    edited = f"providers:\n{STOCK.replace(ours, theirs)}{OTHER}"
    assert plan(_lay(tmp_path, {"providers.yml": edited})) == {}


def test_the_values_decide_and_not_how_they_are_written(tmp_path: Path) -> None:
    written = (
        "providers:\n"
        '  "amsc-i2":  # the old gateway\n'
        "    models: [claude-haiku, 'claude-sonnet', claude-opus]\n"
        "    # ours\n"
        "    default_model: claude-sonnet\n"
        "    base_url: https://api.i2-core.american-science-cloud.org/v1\n"
        '    api_key: "${AMSC_I2_API_KEY}"\n'
    )
    path = _lay(tmp_path, {"providers.yml": written + OTHER}) / "providers.yml"
    assert apply_step(plan, tmp_path) == ["providers.yml"]
    assert path.read_text(encoding="utf-8") == WITHOUT


def test_a_catalog_in_flow_style_is_edited_in_place(tmp_path: Path) -> None:
    block = yaml.safe_load(CATALOG)["providers"]["amsc-i2"]
    flow = yaml.safe_dump(block, default_flow_style=True, width=1000).strip()
    text = f"providers: {{a: 1, amsc-i2: {flow}, b: 2}}  # ours\n"
    path = _lay(tmp_path, {"providers.yml": text}) / "providers.yml"
    assert apply_step(plan, tmp_path) == ["providers.yml"]
    assert path.read_text(encoding="utf-8") == "providers: {a: 1, b: 2}  # ours\n"


def test_the_only_block_leaves_a_catalog_the_build_reads(tmp_path: Path) -> None:
    text = f"providers:  # ours\n{STOCK}"
    path = _lay(tmp_path, {"providers.yml": text}) / "providers.yml"
    assert apply_step(plan, tmp_path) == ["providers.yml"]
    assert path.read_text(encoding="utf-8") == "providers: {}  # ours\n"
    assert load_provider_catalog(tmp_path).entries == {}


def test_line_ends_and_comments_beside_the_block_stay(tmp_path: Path) -> None:
    text = f"# ours\nproviders:\n{OTHER}\n  # the old gateway\n{STOCK}\n# the end"
    path = _lay(tmp_path, {"providers.yml": text.replace("\n", "\r\n")}) / "providers.yml"
    assert apply_step(plan, tmp_path) == ["providers.yml"]
    left = f"# ours\nproviders:\n{OTHER}\n\n# the end"
    assert path.read_bytes().decode("utf-8") == left.replace("\n", "\r\n")


@pytest.mark.parametrize(
    "text",
    [
        CATALOG.replace("amsc-i2:", "amsc-i2: &gateway") + "  ours:\n    <<: *gateway\n",
        f"x-shared: &shared\n{STOCK}providers:\n  <<: *shared\n{OTHER}",
    ],
    ids=["anchor", "merge"],
)
def test_a_block_another_one_needs_stays(tmp_path: Path, text: str) -> None:
    assert plan(_lay(tmp_path, {"providers.yml": text})) == {}


@pytest.mark.parametrize(
    "text",
    ["", "providers:\n", "providers: [\n", "- amsc-i2\n", "providers: [amsc-i2]\n", WITHOUT],
    ids=["empty", "null", "broken", "list", "list-of-names", "without"],
)
def test_a_catalog_without_the_block_has_no_work(tmp_path: Path, text: str) -> None:
    assert plan(_lay(tmp_path, {"providers.yml": text})) == {}


def test_a_catalog_that_is_missing_or_a_link_is_left(tmp_path: Path) -> None:
    write_files(tmp_path, {"profile.yml": "name: x\n", "shared/providers.yml": CATALOG})
    assert plan(tmp_path) == {}
    (tmp_path / "providers.yml").symlink_to("shared/providers.yml")
    assert plan(tmp_path) == {}


# --- what the step cannot judge ----------------------------------------------

_UNREADABLE = {
    "missing": "../elsewhere/site.yml",
    "no-preset": "no-such-preset",
    "no-yaml": "broken.yml",
    "no-mapping": "list.yml",
    "no-text": "latin.yml",
    "folder": "''",
    "no-name": "[site.yml]",
    "no-path": r'"a\0b"',
}


@pytest.mark.parametrize("base", _UNREADABLE.values(), ids=_UNREADABLE)
@pytest.mark.parametrize(
    "holder", ["profile.yml", "tiers/ops.yml", "profiles/lab.yml", "site/base.yml"]
)
def test_a_base_that_cannot_be_read_keeps_the_block(tmp_path: Path, holder: str, base: str) -> None:
    files = {"profile.yml": "extends: site/base.yml\n", "site/base.yml": "name: site\n"}
    for folder in ("", "site/", "tiers/shared/"):
        files |= {f"{folder}broken.yml": "config: [\n", f"{folder}list.yml": "- a\n"}
    _lay(tmp_path, files)
    for folder in ("", "site/"):
        (tmp_path / folder / "latin.yml").write_bytes("name: Zürich\n".encode("latin-1"))
    assert apply_step(plan, _lay(tmp_path / "readable", files)) == ["providers.yml"]
    write_file(tmp_path, holder, f"extends: {base}\n")
    assert plan(tmp_path) == {}


@pytest.mark.parametrize("holder", ["profile.yml", "tiers/ops.yml", "profiles/lab.yml"])
@pytest.mark.parametrize("text", ["config: [\n", "- a\n"], ids=["no-yaml", "no-mapping"])
def test_a_document_that_cannot_be_read_keeps_the_block(
    tmp_path: Path, holder: str, text: str
) -> None:
    assert plan(_lay(tmp_path, {holder: text})) == {}


def test_a_repository_without_a_profile_has_no_work(tmp_path: Path) -> None:
    write_file(tmp_path, "providers.yml", CATALOG)
    assert plan(tmp_path) == {}


@pytest.mark.parametrize("preset", [*list_presets(), "hello_world", "control-assistant"])
@pytest.mark.parametrize("holder", ["profile.yml", "tiers/ops.yml", "profiles/lab.yml"])
def test_a_bundled_preset_is_a_base_that_can_be_read(
    tmp_path: Path, holder: str, preset: str
) -> None:
    extends = f"extends: {preset}\n"
    assert "amsc-i2" not in str(_build(_lay(tmp_path / "alone", {"profile.yml": extends})))
    assert apply_step(plan, _lay(tmp_path / "held", {holder: extends})) == ["providers.yml"]


def test_an_overlay_names_its_base_from_the_root(tmp_path: Path) -> None:
    files = {"profiles/lab.yml": "extends: site.yml\n", "profiles/site.yml": "model: beside\n"}
    with pytest.raises(BuildProfileError):
        _build(_lay(tmp_path, files), "lab")
    assert plan(tmp_path) == {}
    write_file(tmp_path, "site.yml", "model: root\n")
    assert _build(tmp_path, "lab")["model"] == "root"
    assert apply_step(plan, tmp_path) == ["providers.yml"]


@pytest.mark.parametrize("base", ["site.yml", "../site.yml"])
def test_a_base_of_a_login_is_found_from_the_root_or_beside_it(tmp_path: Path, base: str) -> None:
    files = {"tiers/ops.yml": f"extends: {base}\n", "site.yml": "name: site\n"}
    assert apply_step(plan, _lay(tmp_path / "unused", files)) == ["providers.yml"]
    files["site.yml"] += "provider: amsc-i2\n"
    assert plan(_lay(tmp_path / "used", files)) == {}


def test_a_base_outside_the_repository_is_read(tmp_path: Path) -> None:
    shared = write_file(tmp_path, "shared/site.yml", "provider: amsc-i2\n")
    git_repository(tmp_path / "shared")
    root = _lay(tmp_path / "repo", {"profile.yml": "extends: ../shared/site.yml\n"})
    assert plan(root) == {}
    shared.write_text("provider: anthropic\n", encoding="utf-8")
    assert apply_step(plan, root) == ["providers.yml"]


def test_a_base_behind_a_link_names_its_own_base_from_where_it_lies(tmp_path: Path) -> None:
    files = {
        "profile.yml": "extends: linked.yml\n",
        "site/real.yml": "extends: next.yml\n",
        "site/next.yml": "provider: amsc-i2\n",
        "next.yml": "provider: anthropic\n",
    }
    _lay(tmp_path, files)
    (tmp_path / "linked.yml").symlink_to("site/real.yml")
    assert _build(tmp_path)["provider"] == "amsc-i2"
    assert plan(tmp_path) == {}


def test_bases_and_blocks_that_lead_back_to_themselves_end(tmp_path: Path) -> None:
    files = {
        "profile.yml": "extends: a.yml\nx-self: &x\n  again: *x\n",
        "a.yml": "extends: b.yml\n",
        "b.yml": "extends: a.yml\n",
    }
    assert apply_step(plan, _lay(tmp_path / "unused", files)) == ["providers.yml"]
    files["b.yml"] += "provider: amsc-i2\n"
    assert plan(_lay(tmp_path / "used", files)) == {}


def test_the_note_says_when_the_block_goes_and_what_is_left() -> None:
    note = yaml.safe_load((STEP / "entry.yml").read_text(encoding="utf-8"))["note"]
    for name in ("never edited", "nothing uses", f"`{BY_HAND.name[4:]}`", "AMSC_I2_API_KEY"):
        assert name in note


# --- what a person finishes --------------------------------------------------

GUIDE = (BY_HAND / "guide.md").read_text(encoding="utf-8")
MODELS = {
    "claude-haiku": "claude-haiku-5-5",
    "claude-sonnet": "claude-sonnet-5-5",
    "claude-opus": "claude-opus-5-5",
}
MAG = yaml.safe_load(re.search(r"```yaml\n(.*?)```", GUIDE, re.DOTALL)[1])


def _places(root: Path) -> list[tuple[str, int, str]]:
    """The file, the line and the name each sentence of the check gives."""
    found = [re.match(r"`(.+?)` line (\d+) .*?`(.+?)`", said) for said in remaining(root)]
    return [(match[1], int(match[2]), match[3]) for match in found if match]


def test_the_guided_examples_hold() -> None:
    entries, problems = load_ledger(DEPLOYMENT_ENTRIES, "deployment")
    assert problems == []
    (entry,) = [entry for entry in entries if entry.path == BY_HAND]
    assert (entry.format, entry.kind) == (43, "guided")
    assert verify_examples(entry) == []


def test_the_guided_examples_are_trees_the_step_leaves() -> None:
    for case in (BY_HAND / "example").iterdir():
        assert plan(case / "before") == {}


@pytest.mark.parametrize("use", _USES.values(), ids=_USES)
@pytest.mark.parametrize(
    "holder", ["profile.yml", "tiers/ops.yaml", "profiles/lab.yml", "site.yml"]
)
def test_what_keeps_the_block_is_named_with_the_block(
    tmp_path: Path, holder: str, use: str
) -> None:
    files = {"profile.yml": "extends: site.yml\n", "site.yml": "name: site\n"}
    files[holder] = files.get(holder, "name: x\n") + use
    _lay(tmp_path, files)
    assert plan(tmp_path) == {}
    line = files[holder].count("\n")
    assert sorted(_places(tmp_path)) == sorted(
        [(holder, line, "amsc-i2"), ("providers.yml", 2, "amsc-i2")]
    )


def test_an_edited_block_nothing_uses_is_named(tmp_path: Path) -> None:
    edited = CATALOG.replace("${AMSC_I2_API_KEY}", "${OUR_KEY}")
    _lay(tmp_path, {"providers.yml": edited})
    assert remaining(tmp_path) == [
        "`providers.yml` line 2 holds the block of `amsc-i2`, a provider that is gone."
    ]


@pytest.mark.parametrize("holder", ["profile.yml", "tiers/ops.yml", "profiles/lab.yml"])
@pytest.mark.parametrize(
    ("base", "why"),
    [
        ("../site.yml", "`{holder}` extends `../site.yml`, which is not here"),
        ("broken.yml", "`broken.yml` is not valid YAML"),
        ("list.yml", "`list.yml` holds no mapping"),
        ("[a.yml]", "the `extends` of `{holder}` is not one name"),
    ],
)
def test_the_block_a_base_keeps_names_that_base(
    tmp_path: Path, holder: str, base: str, why: str
) -> None:
    files = {"broken.yml": "config: [\n", "list.yml": "- a\n", holder: f"extends: {base}\n"}
    _lay(tmp_path / "repo", files)
    (said,) = remaining(tmp_path / "repo")
    assert said.endswith(f"It was left because {why.format(holder=holder)}.")
    write_file(tmp_path / "repo", "tiers/user.yml", "x: amsc-i2\n")
    assert not any("because" in said for said in remaining(tmp_path / "repo"))


@pytest.mark.parametrize("holder", ["profile.yml", "tiers/ops.yml", "providers.yml"])
def test_a_name_in_a_file_that_does_not_load_is_named(tmp_path: Path, holder: str) -> None:
    text = "# amsc-i2\nprovider: amsc-i2\nx: [\nmodel: anthropic/claude-haiku\n"
    _lay(tmp_path, {"providers.yml": WITHOUT, holder: text})
    assert remaining(tmp_path) == [
        f"`{holder}` line 2 names `amsc-i2`, and the file is not valid YAML: repair the file first."
    ]


_STATED = {"nothing": "", "old": "provider: amsc-i2\n", "new": "provider: amsc-mag\n"}
_STATED["other"] = "provider: cborg\n"
_OWN_MODEL = {
    "base.yml": "claude-haiku",
    "profile.yml": "claude-sonnet",
    "profiles/lab.yml": "claude-opus",
}


@pytest.mark.parametrize("login", ["", "model: claude-haiku\n", "model: ours\n", "model:\n"])
@pytest.mark.parametrize("models", list(itertools.product([False, True], repeat=3)))
def test_an_old_model_is_named_where_a_build_or_a_login_gets_it_from(
    tmp_path: Path, models: tuple[bool, ...], login: str
) -> None:
    for number, providers in enumerate(itertools.product(_STATED.values(), repeat=3)):
        root = tmp_path / str(number)
        files = {
            name: f"name: x\n{provider}{f'model: {_OWN_MODEL[name]}' if model else ''}\n"
            for name, provider, model in zip(_OWN_MODEL, providers, models, strict=True)
        }
        files["profile.yml"] = "extends: base.yml\n" + files["profile.yml"]
        write_files(root, {**files, "tiers/ops.yml": f"name: ops\n{login}"})
        wanted = set()
        for variant in (None, "lab"):
            build = _build(root, variant)
            if build.get("provider") not in ("amsc-i2", "amsc-mag"):
                continue
            wanted |= {(name, own) for name, own in _OWN_MODEL.items() if own == build.get("model")}
            if "haiku" in login:
                assert _login(root, variant)["model"] == "claude-haiku"
                wanted.add(("tiers/ops.yml", "claude-haiku"))
        found = {(name, own) for name, _line, own in _places(root) if own != "amsc-i2"}
        assert found == wanted, files


def _login(root: Path, variant: str | None) -> dict:
    """What the login ``ops`` over the build of *root* under *variant* resolves to."""
    path = root / "tiers" / "ops.yml"
    overlays = [root / "profiles" / f"{variant}.yml"] if variant else []
    return resolve_profile_document(
        yaml.safe_load(path.read_text(encoding="utf-8")),
        path,
        warn=False,
        root_overlays=[yaml.safe_load(over.read_text(encoding="utf-8")) for over in overlays],
    ).raw


def test_a_sentence_says_which_build_reads_the_model(tmp_path: Path) -> None:
    files = {
        "profile.yml": "provider: cborg\nmodel: claude-sonnet\n",
        "profiles/lab.yml": "provider: amsc-mag\n",
        "profiles/night.yml": "provider: amsc-mag\nmodel: claude-opus\n",
        "profiles/test.yml": "provider: amsc-mag\n",
        "tiers/ops.yml": "model: claude-haiku\n",
    }
    says = {
        said.split("`")[1]: said.partition("of its list.")[2]
        for said in remaining(write_files(tmp_path, files))
    }
    assert says == {
        "profile.yml": " Read by the build of `profiles/lab.yml` and `profiles/test.yml`.",
        "profiles/night.yml": "",
        "tiers/ops.yml": " Read by the build of `profiles/lab.yml`, `profiles/night.yml` "
        "and `profiles/test.yml`.",
    }


def test_a_login_that_names_the_provider_asks_it_for_the_model_below(tmp_path: Path) -> None:
    files = {
        "profile.yml": "provider: cborg\nmodel: claude-sonnet\n",
        "tiers/ops.yml": "provider: amsc-mag\n",
    }
    (said,) = remaining(write_files(tmp_path, files))
    assert said.startswith("`profile.yml` line 2 names `claude-sonnet`")
    assert said.endswith("Read by the login `tiers/ops.yml`.")


@pytest.mark.parametrize(
    ("config", "lines"),
    [
        ("  claude_code.aliases: {sonnet: claude-sonnet}\n", [3]),
        ("  claude_code:\n    agent_models:\n      logbook-search: claude-opus\n", [5]),
        ("  a.b: {provider: house, model: {model_id: claude-haiku}}\n", []),
        ("  a.b.provider: house\n  a:\n    c: claude-haiku\n", [5]),
        ("  a.b.provider: {name: house}\n  a.b.model: claude-haiku\n", []),
        ("  a.b.provider: amsc-mag\n  a.b.models: [x, claude-haiku]\n", [4]),
        ("  a.b: claude-haiku\n  a.b: ours\n", []),
        ("  a: {b: claude-haiku}\n  a.b: ours\n", []),
        ("  a.b: anthropic/claude-haiku\n  a.c: claude-haiku-4-5\n  a.d: haiku\n", []),
        ("  # a.b: claude-haiku\n  claude-haiku: x\n", []),
    ],
)
def test_the_provider_nearest_above_a_model_decides(
    tmp_path: Path, config: str, lines: list[int]
) -> None:
    write_file(tmp_path, "profile.yml", f"provider: amsc-mag\nconfig:\n{config}")
    assert [line for _name, line, _model in _places(tmp_path)] == lines


def test_a_feature_that_names_the_provider_itself_asks_it(tmp_path: Path) -> None:
    text = (
        "provider: cborg\nmodel: claude-opus\nconfig:\n"
        "  channel_finder.pipelines.in_context.subagent_provider: amsc-mag\n"
        "  channel_finder.pipelines.in_context.subagent_model: claude-haiku\n"
    )
    write_file(tmp_path, "profile.yml", text)
    assert _places(tmp_path) == [("profile.yml", 5, "claude-haiku")]


def test_an_exclusion_takes_a_model_out_as_the_build_does(tmp_path: Path) -> None:
    files = {
        "profile.yml": "extends: base.yml\nexclude:\n  config:\n    a.b: [claude-haiku]\n",
        "base.yml": "provider: amsc-mag\nconfig:\n  a.b: [claude-haiku, ours]\n",
    }
    assert _build(write_files(tmp_path, files))["config"] == {"a.b": ["ours"]}
    assert remaining(tmp_path) == []
    write_file(tmp_path, "profile.yml", "extends: base.yml\n")
    assert _places(tmp_path) == [("base.yml", 3, "claude-haiku")]


def test_an_agent_file_counts_when_a_build_selects_it(tmp_path: Path) -> None:
    files = {
        "profile.yml": "provider: amsc-mag\nagents: [agents/ours, idle]\n",
        "agent/agents/ours.md": "---\nname: ours\nmodel: claude-opus\n---\nmodel: x\n",
        "agent/agents/idle.md": "---\nname: idle\nmodel: claude-opus\n---\n",
    }
    write_files(tmp_path, files)
    assert _places(tmp_path) == [("agent/agents/ours.md", 3, "claude-opus")]
    write_file(tmp_path, "profile.yml", files["profile.yml"].replace("amsc-mag", "cborg"))
    assert remaining(tmp_path) == []


def test_a_renamed_block_still_lists_the_old_models(tmp_path: Path) -> None:
    renamed = CATALOG.replace("amsc-i2:", "amsc-mag:")
    _lay(tmp_path, {"providers.yml": renamed})
    assert [line for _name, line, _model in _places(tmp_path)] == [5, 7, 8, 9]


def test_what_lies_above_a_base_that_is_missing_is_still_judged(tmp_path: Path) -> None:
    files = {
        "profile.yml": "extends: ../site.yml\nprovider: amsc-mag\nmodel: claude-sonnet\n",
        "profiles/broken.yml": "model: [\n",
    }
    write_files(tmp_path / "repo", files)
    assert _places(tmp_path / "repo") == [("profile.yml", 3, "claude-sonnet")]


def test_a_place_behind_a_link_or_outside_is_named_once(tmp_path: Path) -> None:
    write_file(tmp_path, "shared/site.yml", "provider: &old amsc-i2\nx: *old\n")
    files = {"profile.yml": "extends: ../shared/site.yml\n", "providers.yml": WITHOUT}
    root = _lay(tmp_path / "repo", files)
    (root / "profiles").mkdir()
    (root / "profiles" / "lab.yml").symlink_to("../../shared/site.yml")
    assert {place[:2] for place in _places(root)} == {("profiles/lab.yml", 1)}


def test_a_repository_without_a_profile_names_its_block(tmp_path: Path) -> None:
    write_file(tmp_path, "providers.yml", CATALOG)
    (said,) = remaining(tmp_path)
    assert said.endswith("It was left because `profile.yml` is not here.")


def test_blocks_that_hold_themselves_end(tmp_path: Path) -> None:
    loop = "x: &x\n  again: *x\n  provider: amsc-i2\n"
    files = {"profile.yml": loop + "extends: base.yml\n", "base.yml": loop}
    write_files(tmp_path, files)
    assert _places(tmp_path) == [("base.yml", 3, "amsc-i2"), ("profile.yml", 3, "amsc-i2")]


# --- what the guide says -----------------------------------------------------


def test_the_block_of_the_guide_is_the_one_osprey_ships() -> None:
    assert MAG["providers"] == {"amsc-mag": load_provider_catalog(None).entries["amsc-mag"]}


def test_the_guide_names_a_served_model_for_each_old_one() -> None:
    rows = dict(re.findall(r"^\| `(claude-\w+)` \| `(\S+)` \|$", GUIDE, re.MULTILINE))
    assert rows == MODELS
    assert set(rows.values()) <= set(MAG["providers"]["amsc-mag"]["models"])


def test_following_the_guide_settles_the_example(tmp_path: Path) -> None:
    before = BY_HAND / "example" / "every-place" / "before"
    for path in before.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            if path.name == "providers.yml":
                catalog = yaml.safe_load(text)["providers"]
                del catalog["amsc-i2"]
                text = yaml.safe_dump({"providers": {**MAG["providers"], **catalog}})
            for old, new in {"amsc-i2": "amsc-mag", **MODELS}.items():
                text = re.sub(rf"{old}$", new, text, flags=re.MULTILINE)
            write_file(tmp_path, path.relative_to(before).as_posix(), text)
    assert remaining(tmp_path) == []
    build, entries = _build(tmp_path), load_provider_catalog(tmp_path).entries
    assert build["model"] in entries[build["provider"]]["models"]
    assert _build(tmp_path, "night")["provider"] in entries


def test_a_login_without_its_model_runs_the_one_of_the_deployment(tmp_path: Path) -> None:
    files = {
        "profile.yml": "provider: amsc-mag\nmodel: claude-opus-5-5\n",
        "tiers/ops.yml": "name: ops\nmodel: claude-sonnet\n",
    }
    assert len(remaining(write_files(tmp_path, files))) == 1
    write_file(tmp_path, "tiers/ops.yml", "name: ops\n")
    assert remaining(tmp_path) == []
    assert _login(tmp_path, None)["model"] == "claude-opus-5-5"


def test_the_gateway_key_of_the_guide_keeps_the_user_out(tmp_path: Path) -> None:
    assert "`gateway: none`" in GUIDE
    entry = MAG["providers"]["amsc-mag"]
    assert gateway_for("amsc-mag", MAG["providers"]) is not None
    text = yaml.safe_dump({"providers": {"amsc-mag": {**entry, "gateway": "none"}}})
    write_file(tmp_path, "providers.yml", text)
    assert gateway_for("amsc-mag", load_provider_catalog(tmp_path).entries) is None
    profile = "name: x\nextends: hello-world\nprovider: amsc-mag\n"
    path = write_file(tmp_path, "profile.yml", profile)
    assert load_profile(path).provider == "amsc-mag"
    write_file(
        tmp_path, "profile.yml", f"{profile}config:\n  api.providers.amsc-mag.gateway: none\n"
    )
    with pytest.raises(BuildProfileError, match="Declare the provider there"):
        load_profile(path)
