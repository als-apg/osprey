"""What ``osprey init --revalidate`` refuses, and that it refuses where a build does.

The verb takes preset changes into a repo of the current format. A repo that
``osprey build`` refuses, because its stamp leaves work for ``osprey upgrade``
or because it holds something at a retired path, is refused with the same
words and left as it was.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from osprey.cli.init_cmd import init
from osprey.cli.main import cli
from tests.fixtures.lifecycle_repo import build_exemplar_repo
from tests.fixtures.previous_release import previous_release_repo


def _repo_files(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "flags",
    [["--force"], ["--reset"], ["-d"], ["--dev"]],
    ids=["force", "reset", "detach", "dev"],
)
def test_revalidate_refuses_the_flags_that_make_a_repo(tmp_path: Path, flags: list[str]) -> None:
    root = build_exemplar_repo(tmp_path / "als-exemplar")
    before = _repo_files(root)

    result = CliRunner().invoke(init, [str(root), "--revalidate", *flags])

    assert result.exit_code == 2
    assert flags[0] in result.output
    assert _repo_files(root) == before


def test_revalidate_refuses_a_directory_without_a_profile(tmp_path: Path) -> None:
    result = CliRunner().invoke(init, [str(tmp_path), "--revalidate"])

    assert result.exit_code == 2
    assert "holds no profile.yml" in result.output


@pytest.mark.parametrize("preset", [(), ("--preset", "demo")], ids=["recorded", "switch"])
def test_revalidate_refuses_a_repo_in_the_words_a_build_does(
    tmp_path: Path, preset: tuple[str, ...]
) -> None:
    root = previous_release_repo(tmp_path / "als-exemplar")
    before = _repo_files(root)

    built = CliRunner().invoke(cli, ["build", "--repo", str(root), "--skip-deps"])
    refused = CliRunner().invoke(cli, ["init", str(root), "--revalidate", *preset])

    assert refused.exit_code == built.exit_code == 1, refused.output
    assert refused.output == built.output
    assert "osprey upgrade" in refused.output
    assert _repo_files(root) == before


def test_a_stated_tier_word_unlike_the_presets_is_listed_as_skipped(tmp_path: Path) -> None:
    root = build_exemplar_repo(tmp_path / "als-exemplar")
    profile = root / "profile.yml"
    shipped = "  control_system.writes: asked\n"
    text = profile.read_text(encoding="utf-8")
    assert text.count(shipped) == 1
    # No saved copy and a preset that moved on: every preset value is compared.
    text = text.replace(shipped, "  control_system.writes: allowed\n")
    text = text.replace("  preset_hash: sha256:", "  preset_hash: sha256:01d", 1)
    profile.write_text(text, encoding="utf-8")
    for path in sorted((root / ".osprey").rglob("*"), reverse=True):
        path.unlink() if path.is_file() else path.rmdir()

    result = CliRunner().invoke(init, [str(root), "--revalidate"], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    assert "Left for you: control_system.writes: this profile states `allowed`" in said
    assert "preset `demo` ships `asked`" in said
    assert "DEVIATION" not in said
    assert "control_system.writes: allowed\n" in profile.read_text(encoding="utf-8")
