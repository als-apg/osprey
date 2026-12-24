"""``osprey init --revalidate`` rewrites the scenarios of a 2026.11.1 deployment."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.init_cmd import init
from osprey_facility import source_tree
from osprey_facility.build import build_facility
from tests._builds import FRAMEWORK_CHECKS, init_project
from tests.facility._synthetic_trees import write_tree
from tests.facility.test_scenario_rewrite import BPM_POLARITY, LINE_STOPPED, ORM_DUAL, ring_tree

pytestmark = [pytest.mark.slow]

SCENARIOS = source_tree.path("scenarios")
KEY = "simulation.default_scenarios"


def _revalidate(repo: Path) -> Any:
    result = CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return result


def _plant(tmp_path: Path, scenarios: dict[str, str]) -> Path:
    pytest.importorskip("at")
    repo = init_project(tmp_path, "hello-world", "plant")
    shutil.rmtree(repo / "facility")
    texts = {f"{SCENARIOS}/{name}.yaml": text for name, text in scenarios.items()}
    write_tree(repo / "facility", {**ring_tree(), **texts})
    return repo


def _config(repo: Path) -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load((repo / "profile.yml").read_text())["config"]
    return config


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("bpm-polarity", BPM_POLARITY),
        ("orm-dual-fault", ORM_DUAL),
        ("line-server-stopped", LINE_STOPPED),
    ],
)
def test_a_released_example_scenario_needs_no_edit_by_hand(
    tmp_path: Path, name: str, text: str
) -> None:
    pytest.importorskip("at")
    repo = init_project(tmp_path, "demo", "plant")
    path = repo / "facility" / SCENARIOS / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")

    result = _revalidate(repo)

    build_facility(repo / "facility", project_name="plant", extra_checks=FRAMEWORK_CHECKS)
    assert f"{name}.yaml: `" not in result.output
    assert ("SIM:LTB:STATUS" in result.output) == (name == "line-server-stopped")
    rewritten = path.read_text(encoding="utf-8")
    assert "nothing to rewrite" in _revalidate(repo).output
    assert path.read_text(encoding="utf-8") == rewritten


def test_an_undecided_scenario_is_named_and_the_others_are_rewritten(tmp_path: Path) -> None:
    text = "faults: {SR: {BPM1:X: 0.1}}\n"
    repo = _plant(tmp_path, {"open": text, "sound": "faults: {SR: {BPM1:X: {polarity: -1}}}\n"})

    result = _revalidate(repo)

    scenarios = repo / "facility" / SCENARIOS
    assert (scenarios / "open.yaml").read_text(encoding="utf-8") == text
    assert "errors" in yaml.safe_load((scenarios / "sound.yaml").read_text(encoding="utf-8"))
    assert f"facility/{SCENARIOS}/open.yaml: `faults.SR.BPM1:X`" in result.output


def test_the_start_marks_become_the_start_set_of_the_profile(tmp_path: Path) -> None:
    marked = "start: true\ndescription: On.\n"
    repo = _plant(tmp_path, {"b": marked, "a": marked, "c": "start: false\ndescription: Off.\n"})
    assert _config(repo).get(KEY) is None

    _revalidate(repo)

    assert _config(repo)[KEY] == ["a", "b"]
    assert "start:" not in (repo / "facility" / SCENARIOS / "a.yaml").read_text(encoding="utf-8")
    assert "nothing to rewrite" in _revalidate(repo).output


@pytest.mark.parametrize("where", ["profile.yml", "profiles/night.yml"])
def test_a_start_set_stated_elsewhere_leaves_the_marks(tmp_path: Path, where: str) -> None:
    marked = "start: true\ndescription: On.\n"
    repo = _plant(tmp_path, {"a": marked})
    path = repo / where
    path.parent.mkdir(exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.is_file() else "config:\n"
    path.write_text(text.replace("config:\n", f"config:\n  {KEY}: [still]\n", 1))

    result = _revalidate(repo)

    assert (repo / "facility" / SCENARIOS / "a.yaml").read_text(encoding="utf-8") == marked
    assert f"{SCENARIOS}/a.yaml: `start`" in result.output


def test_a_model_the_profile_does_not_simulate_leaves_its_scenario(tmp_path: Path) -> None:
    repo = _plant(tmp_path, {"a": "stopped_servers: [sim-LINE]\n"})
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    profile.write_text(text.replace("  simulation.models:", "  simulation.models: [SR]", 1))

    result = _revalidate(repo)

    assert f"{SCENARIOS}/a.yaml: `stopped_servers` names `sim-LINE`" in result.output


def test_the_start_set_is_added_above_the_comment_of_the_next_block(tmp_path: Path) -> None:
    repo = _plant(tmp_path, {"b": "start: true\ndescription: On.\n"})
    profile = repo / "profile.yml"
    lines = profile.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith(f"  {KEY}:")]
    text = "".join(kept).rstrip("\n") + "\n\n# What the next block is for.\ndependencies: []\n"
    profile.write_text(text, encoding="utf-8")

    _revalidate(repo)

    after = profile.read_text(encoding="utf-8")
    assert f"  {KEY}: [b]\n" in after
    assert "\n# What the next block is for.\ndependencies:" in after


def _with_parent(repo: Path, line: str) -> None:
    """Give ``profile.yml`` a parent in the repository that states ``line``."""
    (repo / "site.yml").write_text(f"config:\n  {line}\n", encoding="utf-8")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    key = line.partition(": ")[0]
    lines = [held for held in text.splitlines(keepends=True) if not held.startswith(f"  {key}:")]
    profile.write_text("extends: site.yml\n" + "".join(lines), encoding="utf-8")


@pytest.mark.parametrize("parent", ["site.yml", "demo"])
def test_a_start_set_a_parent_states_leaves_the_marks(tmp_path: Path, parent: str) -> None:
    """The bundled ``demo`` preset states a start set of its own."""
    marked = "start: true\ndescription: On.\n"
    repo = _plant(tmp_path, {"a": marked})
    _with_parent(repo, f"{KEY}: [still]")
    profile = repo / "profile.yml"
    text = profile.read_text(encoding="utf-8")
    profile.write_text(text.replace("extends: site.yml", f"extends: {parent}"), encoding="utf-8")

    result = _revalidate(repo)

    assert (repo / "facility" / SCENARIOS / "a.yaml").read_text(encoding="utf-8") == marked
    assert f"{SCENARIOS}/a.yaml: `start`" in result.output
    assert KEY not in _config(repo)


def test_the_models_a_parent_simulates_are_read(tmp_path: Path) -> None:
    repo = _plant(tmp_path, {"a": "stopped_servers: [sim-LINE]\n"})
    _with_parent(repo, "simulation.models: [SR]")

    result = _revalidate(repo)

    assert f"{SCENARIOS}/a.yaml: `stopped_servers` names `sim-LINE`" in result.output


def test_scenarios_that_conflict_after_the_rewrite_are_a_step(tmp_path: Path) -> None:
    repo = _plant(
        tmp_path,
        {
            "a": "stopped_servers: [sim-LINE]\n",
            "b": "faults: {LINE: {LQ:SP: {cal_factor: 0.5}}}\n",
        },
    )

    result = _revalidate(repo)

    assert "#   a and b: LQ:SP" in result.output


def test_a_link_to_nowhere_does_not_stop_the_run(tmp_path: Path) -> None:
    repo = _plant(tmp_path, {"a": "faults: {SR: {BPM1:X: {polarity: -1}}}\n"})
    (repo / "facility/records/.#devices.yaml").symlink_to("someone@host.1234")

    _revalidate(repo)

    text = (repo / "facility" / SCENARIOS / "a.yaml").read_text(encoding="utf-8")
    assert "errors" in yaml.safe_load(text)


@pytest.mark.parametrize("fails", ["profile.yml", "a.yaml"])
def test_a_write_that_fails_keeps_the_start_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    repo = _plant(tmp_path, {"a": "start: true\ndescription: On.\n"})
    write = Path.write_text

    def full(path: Path, *args: Any, **kwargs: Any) -> int:
        if path.is_relative_to(repo) and fails in path.name:
            raise PermissionError(f"cannot write {path}")
        return write(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "write_text", full)
        with pytest.raises(PermissionError):
            CliRunner().invoke(init, [str(repo), "--revalidate"], catch_exceptions=False)
    _revalidate(repo)

    assert _config(repo)[KEY] == ["a"]
    assert _stated(repo, "a") == {"description": "On."}
    assert "nothing to rewrite" in _revalidate(repo).output


def _stated(repo: Path, name: str) -> Any:
    path = repo / "facility" / SCENARIOS / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))
