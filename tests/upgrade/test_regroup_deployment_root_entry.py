"""The automatic root regroup: what its step moves, rewrites and deletes, and what it leaves.

Every plan is held to the engine's rules and applied to a tree under
``tmp_path``, then the step runs again and finds nothing: what it leaves is
named by the by-hand entry, never planned a second time. Trees that hold
another git repository, a link or a certificate directory are made here,
because no checked-in example can hold them.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from osprey.integrations.canopy import PAYLOAD_DIRNAME
from osprey.integrations.canopy.stage import WHEEL_PREFIXES
from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.ledger import load_entry_function
from tests._former_root_layout import FORMER_PATHS, FormerPath
from tests.upgrade.entry_steps import apply_step, git_repository, write_files

ENTRY = DEPLOYMENT_ENTRIES / "002-regroup-deployment-root"
plan = load_entry_function(ENTRY / "step.py", "plan")
remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "004-regroup-deployment-root-by-hand" / "check.py", "remaining"
)
pipeline_remaining = load_entry_function(
    DEPLOYMENT_ENTRIES / "030-regroup-pipeline-and-foreign-data" / "check.py", "remaining"
)


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    return write_files(tmp_path / "repo", {"profile.yml": "name: x\n", **files})


def _files(root: Path) -> dict[str, str]:
    """Every file and link under *root* but git's own, with its text or target."""
    return {
        path.relative_to(root).as_posix(): (
            f"-> {os.readlink(path)}" if path.is_symlink() else path.read_bytes().decode()
        )
        for path in sorted(root.rglob("*"))
        if (path.is_symlink() or path.is_file()) and ".git" not in path.relative_to(root).parts
    }


def _upgrade(root: Path) -> dict[str, str]:
    """Apply the step to *root*, prove a second run plans nothing, and list the files."""
    apply_step(plan, root)
    return _files(root)


# --- moves -------------------------------------------------------------------------


@pytest.mark.parametrize("move", FORMER_PATHS, ids=lambda move: move.old)
def test_each_declared_root_move_is_made(tmp_path: Path, move: FormerPath) -> None:
    inner = "/inner/a.txt" if move.is_dir else ""
    root = _repo(tmp_path, {f"{move.old}{inner}": "x\n"})
    assert _upgrade(root) == {"profile.yml": "name: x\n", f"{move.new}{inner}": "x\n"}
    assert not (root / "data").exists()


def test_a_directory_merges_into_its_new_path_file_by_file(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {"rules/plant.md": "plant\n", "rules/.keep": "", "agent/rules/current.md": "current\n"},
    )
    files = _upgrade(root)
    assert {path for path in files if path != "profile.yml"} == {
        "agent/rules/.keep",
        "agent/rules/current.md",
        "agent/rules/plant.md",
    }
    assert not (root / "rules").exists()


def test_a_clash_stays_and_everything_else_moves(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "rules/plant.md": "old\n",
            "rules/orbit.md": "orbit\n",
            "agent/rules/plant.md": "new\n",
            "ci-extra.yml": "old\n",
            "ops/ci-extra.yml": "new\n",
            "skills/a/SKILL.md": "a\n",
        },
    )
    files = _upgrade(root)
    assert files["rules/plant.md"] == files["ci-extra.yml"] == "old\n"
    assert files["agent/rules/plant.md"] == files["ops/ci-extra.yml"] == "new\n"
    assert "agent/rules/orbit.md" in files
    assert "agent/skills/a/SKILL.md" in files
    assert len(remaining(root)) == 2


def test_a_file_where_a_directory_is_needed_stops_only_its_own_move(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"rules/a.md": "a\n", "agent": "a file\n", "scripts/run.sh": "x\n"})
    files = _upgrade(root)
    assert files["rules/a.md"] == "a\n"
    assert "ops/scripts/run.sh" in files


def test_a_directory_of_another_repository_is_not_moved(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "profile.yml": "optimizer:\n  environments_dir: scripts/envs\n",
            "scripts/run.sh": "x\n",
            "data/facility/identity.yaml": "x\n",
            "data/facility/vendor/machine/a.yaml": "x\n",
            "rules/a.md": "a\n",
        },
    )
    git_repository(root / "scripts")
    git_repository(root / "data" / "facility" / "vendor" / "machine")
    files = _upgrade(root)
    assert files["profile.yml"] == "optimizer:\n  environments_dir: scripts/envs\n"
    assert "scripts/run.sh" in files
    assert "data/facility/identity.yaml" in files
    assert "agent/rules/a.md" in files
    assert [line for line in remaining(root) if "another git repository" in line]


def test_nothing_moves_into_a_new_path_of_another_repository(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"data/facility/identity.yaml": "x\n", "facility/.keep": ""})
    git_repository(root / "facility")
    assert "data/facility/identity.yaml" in _upgrade(root)


def test_a_relative_link_that_would_lose_its_target_stays(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"rules/a.md": "a\n", "shared/b.md": "b\n"})
    (root / "rules" / "b.md").symlink_to("../shared/b.md")
    (root / "rules" / "c.md").symlink_to("a.md")
    (root / "skills").symlink_to("shared")
    (root / "hooks").symlink_to(tmp_path)
    files = _upgrade(root)
    assert files["rules/b.md"] == "-> ../shared/b.md"
    assert files["agent/rules/c.md"] == "-> a.md"
    assert files["skills"] == "-> shared"
    assert files["agent/hooks"] == f"-> {tmp_path}"
    assert len(remaining(root)) == 2


# --- certificates -------------------------------------------------------------------


def test_the_certificates_of_both_old_places_arrive_with_their_mode(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "data/.runtime/certs/key.pem": "key\n",
            "data/.runtime/bluesky_curve/proxy.key": "one\n",
            "data/bluesky_va_curve/proxy.key": "two\n",
        },
    )
    (root / "data/bluesky_va_curve/proxy.key").chmod(0o600)
    files = _upgrade(root)
    assert files == {
        "profile.yml": "name: x\n",
        "var/runtime/certs/key.pem": "key\n",
        "var/runtime/bluesky_curve/proxy.key": "one\n",
        "var/runtime/bluesky_va_curve/proxy.key": "two\n",
    }
    assert (root / "var/runtime/bluesky_va_curve/proxy.key").stat().st_mode & 0o777 == 0o600


def test_a_clashing_certificate_keeps_every_set_whole(tmp_path: Path) -> None:
    certificates = {
        "data/.runtime/bluesky_curve/proxy.key": "one\n",
        "data/.runtime/bluesky_curve/proxy.key_secret": "one\n",
        "data/bluesky_curve/proxy.key": "two\n",
        "data/bluesky_curve/publisher.key": "two\n",
    }
    root = _repo(tmp_path, {**certificates, "rules/a.md": "a\n"})
    files = _upgrade(root)
    assert {path: files.get(path) for path in certificates} == certificates
    assert not (root / "var").exists()
    assert "agent/rules/a.md" in files


# --- data/ and the data: line ---------------------------------------------------------


def test_data_dissolves_around_finder_files_and_the_shipped_readme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = plan.__globals__
    monkeypatch.setitem(step, "_SHIPPED_READMES", {_sha256("shipped\n")})
    root = _repo(
        tmp_path,
        {
            "data/README.md": "shipped\n",
            "data/.DS_Store": "finder\n",
            "data/canopy/.DS_Store": "finder\n",
            "data/canopy/library/a.json": "{}\n",
            "rules/.DS_Store": "finder\n",
        },
    )
    assert _upgrade(root) == {"profile.yml": "name: x\n", "web/canopy/library/a.json": "{}\n"}
    assert not (root / "data").exists()
    assert not (root / "rules").exists()


def _sha256(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def test_the_steps_frozen_facts_are_the_ones_the_repo_declares() -> None:
    step = plan.__globals__
    assert step["_CANOPY_PAYLOAD"] == PAYLOAD_DIRNAME
    assert step["_CANOPY_WHEELS"] == WHEEL_PREFIXES


def test_an_edited_readme_and_every_other_file_of_data_stay(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"data/README.md": "mine\n", "data/raw/a.csv": "1\n"})
    assert plan(root) == {}
    [sentence] = remaining(root)
    assert "`data/README.md`, `data/raw/`" in sentence


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_the_data_line_goes_and_every_other_byte_stays(tmp_path: Path, newline: str) -> None:
    text = "# top\nname: x   # who\ndata: ./data   # the tree\n\n# below\nconfig: {}\n"
    root = _repo(tmp_path, {"profile.yml": text.replace("\n", newline)})
    kept = "# top\nname: x   # who\n\n# below\nconfig: {}\n"
    assert _upgrade(root) == {"profile.yml": kept.replace("\n", newline)}


def test_the_data_line_goes_from_every_document_the_build_reads(tmp_path: Path) -> None:
    layers = ["tiers/a.yml", "profiles/b.yml", "personas/c.yml", "base.yml"]  # retired-spelling
    root = _repo(
        tmp_path,
        {
            "profile.yml": "extends: ./base.yml\ndata: data\n",
            **dict.fromkeys(layers, "name: y\ndata: data\n"),
            "unrelated.yml": "data: data\n",
        },
    )
    files = _upgrade(root)
    assert {path for path, text in files.items() if "data:" in text} == {"unrelated.yml"}


@pytest.mark.parametrize(
    ("documents", "why"),
    [
        ({"profile.yml": "data: ../shared\n"}, "outside the repository"),
        ({"profile.yml": "data: a\n", "tiers/t.yml": "data: b\n"}, "two directories"),
        ({"profile.yml": "data: facility\n"}, "a current entry"),
        ({"profile.yml": "data: .\n"}, "the root itself"),
        ({"profile.yml": "data: vendor/machine\n"}, "another git repository"),
        ({"profile.yml": "data:\n"}, "nothing"),
    ],
)
def test_a_data_value_naming_no_single_directory_keeps_the_rendered_sources(
    tmp_path: Path, documents: dict[str, str], why: str
) -> None:
    root = _repo(
        tmp_path,
        {
            **documents,
            "data/facility/identity.yaml": "x\n",
            "vendor/machine/facility/identity.yaml": "x\n",
            "rules/a.md": "a\n",
        },
    )
    git_repository(root / "vendor" / "machine")
    files = _upgrade(root)
    assert "data/facility/identity.yaml" in files, why
    assert "agent/rules/a.md" in files
    for path, text in documents.items():
        assert files[path] == text


@pytest.mark.parametrize("value", ["content", "./content/", "{root}/content"])
def test_a_data_value_naming_one_other_directory_is_followed(tmp_path: Path, value: str) -> None:
    root = tmp_path / "repo"
    _repo(
        tmp_path,
        {
            "profile.yml": f"name: x\ndata: {value.format(root=root)}\n",
            "content/facility/identity.yaml": "x\n",
            "content/.DS_Store": "finder\n",
        },
    )
    assert _upgrade(root) == {"profile.yml": "name: x\n", "facility/identity.yaml": "x\n"}
    assert not (root / "content").exists()


def test_the_data_line_stays_while_its_directory_holds_anything_else(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "profile.yml": "name: x\ndata: content\n",
            "content/facility/identity.yaml": "x\n",
            "content/notes.md": "mine\n",
        },
    )
    files = _upgrade(root)
    assert files["profile.yml"] == "name: x\ndata: content\n"
    assert "facility/identity.yaml" in files
    left = remaining(root)
    assert "`content/` still holds `content/notes.md`" in left[0]
    assert "holds `data: content`" in left[1]


@pytest.mark.parametrize("target", ["shared", "../shared", "{tmp}/shared", "../gone"])
def test_the_data_line_stays_while_data_is_a_link(tmp_path: Path, target: str) -> None:
    """The step enters no link, so the line waits for the person with what lies behind it."""
    target = target.format(tmp=tmp_path)
    documents = {
        "profile.yml": "name: x\ndata: data   # ours\n",
        "tiers/operator.yml": "data: ./data/\n",
    }
    shared = {"facility/identity.yaml": "x\n"}
    root = _repo(tmp_path, {**documents, "rules/a.md": "a\n"})
    write_files(root / "shared", shared)
    write_files(tmp_path / "shared", shared)
    (root / "data").symlink_to(target)
    files = _upgrade(root)
    assert {rel: files[rel] for rel in documents} == documents
    assert files["data"] == f"-> {target}"
    assert "agent/rules/a.md" in files

    lines = [sentence for sentence in remaining(root) if " holds `data: " in sentence]
    assert lines == [
        f"`{rel}` line {number} holds `data: {said}`, and `data` is a link to `{target}`; once "
        "what the build read there stands at its new path here, delete the line and the link"
        for rel, number, said in (("profile.yml", 2, "data"), ("tiers/operator.yml", 1, "./data/"))
    ]
    facility = "`data/facility` is still at its old path; move it to `facility`"
    assert (facility in remaining(root)) == (target != "../gone")
    assert pipeline_remaining(root) == []

    (root / "data").unlink()
    write_files(
        root,
        {
            "profile.yml": "name: x\n",
            "tiers/operator.yml": "{}\n",
            "facility/identity.yaml": "x\n",
        },
    )
    assert remaining(root) == []


def test_the_data_line_stays_while_data_is_another_repository(tmp_path: Path) -> None:
    text = "name: x\ndata: data\n"
    root = _repo(tmp_path, {"profile.yml": text, "data/facility/identity.yaml": "x\n"})
    git_repository(root / "data")
    assert _upgrade(root)["profile.yml"] == text
    [directory, line] = remaining(root)
    assert "`data` is another git repository; move it to `facility`" in directory
    assert line.startswith("`profile.yml` line 2 holds `data: data`; once")
    assert pipeline_remaining(root) == []


# --- values and patterns --------------------------------------------------------------


def test_path_values_follow_the_moves_with_their_spelling_and_comments(tmp_path: Path) -> None:
    text = (
        "services:\n"
        "  worker: {template: services/worker, path: services/worker}  # ours\n"
        "config:\n"
        "  code_review.prompt: './data/code_review/reviewer.md'   # its prompt\n"
        '  services: {qmd: {models_dir: "data/.runtime/models"}}\n'
        "  modules:\n"
        "    web_terminals.landing:\n"
        "      notices:\n"
        "        - data/landing/working-safely.md   # shown first\n"
        "        - rules of the house\n"
        "rules:\n"
        "  - rules/safety\n"
        "lifecycle:\n"
        "  pre_build:\n"
        "    - {run: sh run.sh, cwd: scripts}\n"
        "  post_build:\n"
        "    - {run: ls, cwd: data/facility}\n"
    )
    root = _repo(tmp_path, {"profile.yml": text})
    moved = (
        text.replace("template: services/worker", "template: ops/services/worker")
        .replace("./data/code_review/", "./agent/code_review/")
        .replace("data/.runtime/models", "var/runtime/models")
        .replace("data/landing/", "web/landing/")
        .replace("cwd: scripts", "cwd: ops/scripts")
    )
    assert _upgrade(root) == {"profile.yml": moved}


def test_absolute_and_anchored_values_are_left_for_the_person(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    text = (
        "config:\n"
        f"  code_review.prompt: {root}/data/code_review/r.md\n"
        "  services.qmd.models_dir: '{project_root}/data/.runtime/models'\n"
    )
    _repo(tmp_path, {"profile.yml": text})
    assert plan(root) == {}
    left = remaining(root)
    assert f"change it to `{root}/agent/code_review/r.md`" in left[0]
    assert "change it to `{project_root}/var/runtime/models`" in left[1]


def test_a_value_naming_a_path_that_stays_is_not_rewritten(tmp_path: Path) -> None:
    text = "config:\n  code_review.prompt: data/code_review/r.md\n"
    root = _repo(
        tmp_path,
        {
            "profile.yml": text,
            "data/code_review/r.md": "old\n",
            "agent/code_review/r.md": "new\n",
            ".dockerignore": "data/code_review\nscripts/\n",
        },
    )
    files = _upgrade(root)
    assert files["profile.yml"] == text
    assert files[".dockerignore"] == "data/code_review\nops/scripts/\n"


def test_a_profile_no_reader_takes_and_a_linked_one_are_left_alone(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"profile.yml": "name: [\ndata: data\n", "rules/a.md": "a\n"})
    (tmp_path / "shared.yml").write_text("data: data\n", encoding="utf-8")
    (root / "tiers").mkdir()
    (root / "tiers" / "a.yml").symlink_to(tmp_path / "shared.yml")
    files = _upgrade(root)
    assert files["profile.yml"] == "name: [\ndata: data\n"
    assert (tmp_path / "shared.yml").read_text(encoding="utf-8") == "data: data\n"
    assert len(remaining(root)) == 2


def test_ignore_patterns_keep_their_spelling(tmp_path: Path) -> None:
    text = "# scripts/\nscripts/\n!/services\n./rules/private/*\n**/scripts\n*.pyc\r\nhooks\r\n"
    root = _repo(tmp_path, {".dockerignore": text})
    assert _upgrade(root)[".dockerignore"] == (
        "# scripts/\nops/scripts/\n!/ops/services\n./agent/rules/private/*\n**/scripts\n"
        "*.pyc\r\nagent/hooks\r\n"
    )


def test_the_pipeline_file_is_never_written(tmp_path: Path) -> None:
    text = "include:\n  - local: ci-extra.yml\n"
    root = _repo(tmp_path, {".gitlab-ci.yml": text, "ci-extra.yml": "{}\n"})
    assert _upgrade(root)[".gitlab-ci.yml"] == text


# --- canopy ---------------------------------------------------------------------------


def test_stale_canopy_staging_goes_with_a_change_and_only_then(tmp_path: Path) -> None:
    stale = {
        "canopy_payload/a/index.json": "{}\n",
        "canopy-1.0-py3-none-any.whl": "wheel\n",
        "pydmconverter-1.0-py3-none-any.whl": "wheel\n",
    }
    root = _repo(tmp_path, {**stale, "osprey_framework-1.0-py3-none-any.whl": "wheel\n"})
    assert plan(root) == {}
    write_files(root, {"rules/a.md": "a\n"})
    assert set(_upgrade(root)) == {
        "profile.yml",
        "agent/rules/a.md",
        "osprey_framework-1.0-py3-none-any.whl",
    }
    assert not (root / "canopy_payload").exists()


# --- extends bases --------------------------------------------------------------------


def test_an_extends_line_follows_its_base_and_every_other_byte_stays(tmp_path: Path) -> None:
    profile = "name: x\r\nextends:   './scripts/base.yml'   # shared\r\nmodel: y\r\n"
    base = "# the shared part\nextends: ../site.yml  # outside\ndata: data\n"
    root = _repo(
        tmp_path, {"profile.yml": profile, "scripts/base.yml": base, "site.yml": "model: z\n"}
    )
    assert _upgrade(root) == {
        "profile.yml": profile.replace("./scripts/", "./ops/scripts/"),
        "ops/scripts/base.yml": "# the shared part\nextends: ../../site.yml  # outside\n",
        "site.yml": "model: z\n",
    }
    assert remaining(root) == []


def test_a_base_beside_the_file_that_names_it_keeps_its_name(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "profile.yml": "extends: scripts/a.yml\n",
            "scripts/a.yml": "extends: b.yml\n",
            "scripts/b.yml": "model: z\n",
        },
    )
    files = _upgrade(root)
    assert files["profile.yml"] == "extends: ops/scripts/a.yml\n"
    assert files["ops/scripts/a.yml"] == "extends: b.yml\n"


def test_a_variant_names_its_base_from_the_root_and_a_login_file_from_beside_it(
    tmp_path: Path,
) -> None:
    root = _repo(
        tmp_path,
        {
            "profiles/lab.yml": "extends: scripts/lab.yml\n",
            "tiers/operator.yml": "extends: ../scripts/login.yml\n",
            "scripts/lab.yml": "model: a\n",
            "scripts/login.yml": "model: b\n",
        },
    )
    files = _upgrade(root)
    assert files["profiles/lab.yml"] == "extends: ops/scripts/lab.yml\n"
    assert files["tiers/operator.yml"] == "extends: ../ops/scripts/login.yml\n"
    assert remaining(root) == []


def test_a_base_that_stays_keeps_its_line(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "profile.yml": "extends: scripts/base.yml\n",
            "scripts/base.yml": "model: old\n",
            "ops/scripts/base.yml": "model: new\n",
        },
    )
    assert plan(root) == {}
    (root / "scripts" / "base.yml").unlink()
    assert remaining(root) == [
        "`profile.yml` line 1 extends `scripts/base.yml`, which is not there; change it to "
        "`ops/scripts/base.yml`"
    ]


def test_a_base_the_step_cannot_respell_is_named(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    text = f"x-base: &base ../scripts/shared.yml\nextends: {root}/scripts/base.yml\n"
    write_files(
        root,
        {
            "profile.yml": text,
            "tiers/operator.yml": "extends: &base ../scripts/shared.yml\nname: *base\n",
            "scripts/base.yml": "model: a\n",
            "scripts/shared.yml": "model: b\n",
        },
    )
    assert _upgrade(root)["profile.yml"] == text
    assert remaining(root) == [
        f"`profile.yml` line 2 extends `{root}/scripts/base.yml`, which is not there; change it "
        f"to `{root}/ops/scripts/base.yml`",
        "`tiers/operator.yml` line 1 extends `../scripts/shared.yml`, which is not there; change "
        "it to `../ops/scripts/shared.yml`",
    ]


def test_a_base_no_move_explains_is_the_builds_to_refuse(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"profile.yml": "extends: demo\n", "tiers/a.yml": "extends: b.yml\n"})
    assert remaining(root) == []


# --- machine trees ---------------------------------------------------------------------


def test_a_machine_line_follows_its_tree_and_every_other_byte_stays(tmp_path: Path) -> None:
    """In the profile, an overlay and a base alike, each read from the deployment root."""
    overlay = "machine:   './project/lab/'   # the lab's\r\nmodel: y\r\n"
    root = _repo(
        tmp_path,
        {
            "profile.yml": "machine: services/site  # ours\nextends: scripts/base.yml\n",
            "profiles/lab.yml": overlay,
            "scripts/base.yml": "machine: project/lab\n",
            "services/site/identity.yaml": "code: S\n",
            "project/lab/identity.yaml": "code: L\n",
        },
    )
    files = _upgrade(root)
    assert files["profile.yml"] == (
        "machine: ops/services/site  # ours\nextends: ops/scripts/base.yml\n"
    )
    assert files["profiles/lab.yml"] == overlay.replace("./project/", "./ops/project/")
    assert files["ops/scripts/base.yml"] == "machine: ops/project/lab\n"
    assert remaining(root) == []


def test_a_machine_that_does_not_move_keeps_its_line(tmp_path: Path) -> None:
    """A tree that stands only on another host's checkout is not here to follow."""
    files = {
        "profile.yml": "machine: project\n",
        "profiles/lab.yml": "machine: scripts/lab\n",
        "profiles/site.yml": "machine: machines/site\n",
        "project/identity.yaml": "code: old\n",
        "ops/project/identity.yaml": "code: new\n",
        "scripts/run.sh": "ls\n",
    }
    root = _repo(tmp_path, files)
    after = _upgrade(root)
    assert {rel: after[rel] for rel in files if rel != "scripts/run.sh"} == {
        rel: text for rel, text in files.items() if rel != "scripts/run.sh"
    }
    (root / "project" / "identity.yaml").unlink()
    assert remaining(root) == [
        "`profile.yml` line 1 names the machine tree `project`, which is not there; change it to "
        "`ops/project`"
    ]


def test_a_machine_the_step_cannot_respell_is_named(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    documents = {
        "profile.yml": f"machine: {root}/project/lab\n",
        "profiles/anchored.yml": "machine: &lab project/lab\nname: *lab\n",
        "profiles/dotted.yml": "machine: profiles/../project/lab\n",
        "profiles/merged.yml": "x-lab: &lab {machine: project/lab}\n<<: *lab\n",
    }
    write_files(root, {**documents, "project/lab/identity.yaml": "code: L\n"})
    files = _upgrade(root)
    assert {rel: files[rel] for rel in documents} == documents
    left = remaining(root)
    assert left[0] == (
        f"`profile.yml` line 1 names the machine tree `{root}/project/lab`, which is not there; "
        f"change it to `{root}/ops/project/lab`"
    )
    assert [line.split("` line ")[0].lstrip("`") for line in left] == list(documents)


def test_a_directory_holding_only_hidden_files_is_an_old_path_here(tmp_path: Path) -> None:
    """The root's sources include hidden files, so a directory of them moves whole."""
    root = _repo(tmp_path, {"rules/.gitkeep": ""})
    assert plan(root) == {"agent/rules": "rules"}
    assert remaining(root) != []
    assert _upgrade(root) == {"profile.yml": "name: x\n", "agent/rules/.gitkeep": ""}
    assert remaining(root) == []


def test_a_value_a_merge_brings_in_is_followed_where_it_stands(tmp_path: Path) -> None:
    merged = "<<: {config: {<<: {facility_knowledge.bundle_path: content/facility/a}}}\n"
    root = _repo(tmp_path, {"profile.yml": f"data: content\n{merged}", "content/facility/a/b": "x"})
    assert _upgrade(root)["profile.yml"] == merged.replace("content/facility", "facility")
    assert remaining(root) == []


def test_a_merged_value_that_is_overridden_is_not_named(tmp_path: Path) -> None:
    profile = (
        "<<: {config: {code_review.prompt: data/code_review/a.md}}\n"
        "config: {code_review.prompt: agent/code_review/a.md}\n"
    )
    assert remaining(_repo(tmp_path, {"profile.yml": profile})) == []


def test_a_data_line_a_merge_brings_in_is_named(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"profile.yml": "<<: {data: content}\n", "content/facility/a": "x"})
    apply_step(plan, root)
    assert any("line 1 holds `data: content`" in sentence for sentence in remaining(root))
    (root / "profile.yml").write_text("<<: {data: /elsewhere}\n", encoding="utf-8")
    [sentence] = pipeline_remaining(root)
    assert sentence.startswith("`profile.yml` line 1 holds `data: /elsewhere`")
