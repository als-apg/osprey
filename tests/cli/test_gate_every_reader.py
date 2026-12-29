"""Every command that reads a deployment repo passes the upgrade gate first.

A repo whose stamp leaves blocking work for ``osprey upgrade`` is refused by
each such command with one message naming the entry and the command that does
it, before anything in the repo is read or written. A repo whose pending work
is only a notice goes on, printing the notice. ``osprey upgrade``, a first
``osprey init`` and ``scaffold pull --list`` are not gated. An inventory walks
the whole click tree: every command is either proved to be gated here or named
in an exempt table with its reason, so a command added later cannot skip the
gate unnoticed.

The repo is a demo deployment as ``osprey init`` writes it, so stamped
current; removing its deployment stamp and moving ``agent/rules`` back to
``rules`` leaves deployment entry 002 with work, as on a 2026.11 repo.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner, Result

from osprey.cli.main import cli
from osprey.upgrade import gate
from osprey.upgrade.stamp import DEPLOYMENT_STAMP, current_deployment_format
from osprey_facility.format_stamp import FORMAT_STAMP_NAME
from tests._builds import init_project
from tests._former_root_layout import FORMER_LOGIN_DIR
from tests.fixtures.machine_repository import git_init, git_refusal
from tests.upgrade.entry_steps import snapshot

pytestmark = [pytest.mark.slow]

PROJECT = "demo"

#: The deployment entry an unregrouped root leaves with work.
REGROUP = "002-regroup-deployment-root"

#: The facility entry a tree with a source at its old path leaves with work.
FACILITY_REGROUP = "002-regroup-facility-tree"

#: The first line of every gate refusal.
REFUSED = "needs upgrading before this release reads it"

#: Each gated command, by its click path, with the arguments that run it.
#: ``{repo}`` stands for the deployment, ``{tier}`` for one of its tier files,
#: ``{export}`` for an input file, ``{fixtures}`` for a directory of replay
#: fixtures and ``{out}`` for an output directory outside it.
GATED: dict[str, list[list[str]]] = {
    "build": [["build", "--repo", "{repo}"]],
    "up": [
        ["up", "-d", "--repo", "{repo}"],
        ["up", "-d", "--as-built", "--repo", "{repo}"],
        ["up", "-d", "--build", "--repo", "{repo}"],
    ],
    "restart": [
        ["restart", "-d", "--repo", "{repo}"],
        ["restart", "-d", "--as-built", "--repo", "{repo}"],
    ],
    "init --force": [["init", "{repo}", "--preset", "demo", "--force"]],
    "init --reset": [["init", "{repo}", "--preset", "demo", "--reset"]],
    "init --revalidate": [
        ["init", "{repo}", "--revalidate"],
        ["init", "{repo}", "--revalidate", "--preset", "demo"],
    ],
    "validate": [
        ["validate", "--repo", "{repo}"],
        ["validate", "{repo}"],
        ["validate", "{repo}/profile.yml"],
        ["validate", "{tier}"],
    ],
    "profile validate": [["profile", "validate", "{repo}/profile.yml"]],
    "profile card": [["profile", "card", "--repo", "{repo}"]],
    "profile panels": [["profile", "panels", "--repo", "{repo}"]],
    "profile renders": [["profile", "renders", "--repo", "{repo}"]],
    "facility validate": [["facility", "validate", "--repo", "{repo}"]],
    "facility show": [["facility", "show", "--repo", "{repo}"]],
    "facility import mml": [["facility", "import", "mml", "{export}", "--repo", "{repo}"]],
    "facility import pyaml": [["facility", "import", "pyaml", "{export}", "--repo", "{repo}"]],
    "facility import list": [["facility", "import", "list", "{export}", "--repo", "{repo}"]],
    "facility import relations": [
        ["facility", "import", "relations", "{export}", "--layer", "cables", "--repo", "{repo}"]
    ],
    "facility export mml": [
        [
            "facility",
            "export",
            "mml",
            "--ring",
            "ring",
            "--mode",
            "mode",
            "--out",
            "{out}",
            "--repo",
            "{repo}",
        ]
    ],
    "scaffold ci": [["scaffold", "ci", "--force", "--repo", "{repo}"]],
    "scaffold systemd": [["scaffold", "systemd", "--force", "--repo", "{repo}"]],
    "scaffold tiers": [["scaffold", "tiers", "--force", "--repo", "{repo}"]],
    "scaffold pull": [["scaffold", "pull", "demo:data/facility/knowledge", "--repo", "{repo}"]],
    "scaffold list": [["scaffold", "list", "--repo", "{repo}"]],
    "scaffold claim": [["scaffold", "claim", "rules", "--repo", "{repo}"]],
    "scaffold diff": [["scaffold", "diff", "rules", "--repo", "{repo}"]],
    "scaffold unclaim": [["scaffold", "unclaim", "rules", "--repo", "{repo}"]],
    "scaffold web-terminals lint": [["scaffold", "web-terminals", "lint", "--repo", "{repo}"]],
    "scaffold web-terminals render": [
        ["scaffold", "web-terminals", "render", "-o", "{out}", "--repo", "{repo}"]
    ],
    "app new": [["app", "new", "beam-tool", "--repo", "{repo}"]],
    "app add": [["app", "add", "lattice", "--repo", "{repo}"]],
    "app check": [["app", "check", "--repo", "{repo}"]],
    "users list": [["users", "list", "--repo", "{repo}"]],
    "users remove": [["users", "remove", "alice", "-y", "--repo", "{repo}"]],
    "users prune": [["users", "prune", "-y", "--repo", "{repo}"]],
    "users seed": [["users", "seed", "--repo", "{repo}"]],
    "users login-url": [["users", "login-url", "alice", "--repo", "{repo}"]],
    "users passwd": [["users", "passwd", "alice", "--repo", "{repo}"]],
    "users env": [["users", "env", "--repo", "{repo}"]],
    "set": [["set", "model=claude-opus-5", "--repo", "{repo}"]],
    "web": [["web", "--repo", "{repo}"]],
    "watchdog replay": [
        ["watchdog", "replay", "{fixtures}", "--profile", "{repo}"],
        ["watchdog", "replay", "{fixtures}", "--project-dir", "{repo}"],
    ],
}

#: Every other command that runs, with why it is not gated.
EXEMPT: dict[str, str] = {
    # Usable on an unmigrated tree by design: they read the running stack.
    "down": "stops the running stack; usable on an unmigrated tree",
    "status": "reports the running stack; usable on an unmigrated tree",
    "logs": "follows the running stack's logs; usable on an unmigrated tree",
    "reset": "tears the deployment down and deletes runtime state, like down",
    # Read the running deployment or its build zone, never the source zone.
    "chat": "talks to the running agent",
    "query": "queries the running agent",
    "config": "prints the profile as it stands on disk, reading no path in it",
    "agent-record export": "reads the running agent record",
    "agent-record health": "reads the running agent record",
    "sim apply": "drives the running simulator",
    "sim list": "lists the running simulator's scenarios",
    "sim reset": "returns the running simulator to its start state",
    "sim status": "reports the running simulator",
    "web sessions clear": "clears the running web terminal's sessions",
    "web stop": "stops a running web terminal",
    "feedback export": "reads the running deployment's feedback store",
    "feedback list": "reads the running deployment's feedback store",
    "write-authorization approve": "acts on the running deployment's grants",
    "write-authorization list": "reads the running deployment's grants",
    "write-authorization revoke": "acts on the running deployment's grants",
    "knowledge seed-from-ttl": "reads the build's graph and writes the bundle it is given",
    "upgrade": "reports the stamp; reads an unmigrated repo by design",
    # Every command of these two groups works from the config of the build.
    **dict.fromkeys(
        (
            "ariel attachments backfill",
            "ariel enhance",
            "ariel ingest",
            "ariel migrate",
            "ariel models",
            "ariel purge",
            "ariel qmd-resync",
            "ariel quickstart",
            "ariel reembed",
            "ariel search",
            "ariel status",
            "ariel sync",
            "ariel vocab-check",
            "ariel watch",
            "ariel web",
        ),
        "works on the logbook store the build's config names",
    ),
    **dict.fromkeys(
        (
            "channel-finder benchmark",
            "channel-finder preview",
            "channel-finder validate",
            "channel-finder web",
        ),
        "reads the channel databases of the build",
    ),
    # Resolve no deployment repo.
    "health": "checks the host and the services it finds",
    "theme-lab": "runs without a deployment",
    "archive": "reads an archiver it is pointed at",
    "history": "reads an archiver it is pointed at",
    "audit": "reads an audit log it is pointed at",
    "profile artifacts": "lists bundled artifacts",
    "profile presets": "lists bundled presets",
    "agent-record serve": "serves the agent record it is configured with",
    "artifacts web": "serves the artifact gallery",
    "scaffold apps": "a retired verb that only says what replaced it",
    "vendor fetch": "fills the vendor cache",
    "vendor verify": "checks the vendor cache",
    "knowledge regen-index": "rewrites the bundle it is given",
    "knowledge validate": "checks the bundle it is given",
    # Groups that only print their help when run bare.
    "scaffold": "prints help",
    "scaffold web-terminals": "prints help",
}


def _commands() -> list[str]:
    """Every command path click runs: leaves, and groups that run without a subcommand."""
    found: list[str] = []

    def walk(group: click.Group, prefix: tuple[str, ...]) -> None:
        ctx = click.Context(group, info_name=prefix[-1] if prefix else "osprey")
        for name in group.list_commands(ctx):
            command = group.get_command(ctx, name)
            if command is None:
                continue
            path = (*prefix, name)
            if isinstance(command, click.Group):
                if command.invoke_without_command:
                    found.append(" ".join(path))
                walk(command, path)
            else:
                found.append(" ".join(path))

    walk(cli, ())
    return found


def test_every_command_is_gated_or_exempt_with_a_reason() -> None:
    commands = set(_commands())
    gated = {form.split(" --", 1)[0] for form in GATED}
    classified = gated | set(EXEMPT)
    assert not gated & set(EXEMPT)
    assert commands - classified == set(), "classify each new command: gate it, or exempt why"
    assert classified - commands == set(), "a classified command no longer exists"
    assert all(EXEMPT.values())


_CASES = [
    pytest.param(args, id=" ".join(arg for arg in args if "{" not in arg))
    for forms in GATED.values()
    for args in forms
]

#: Commands that leave a current repo as it is, run on one whose pending work is a notice.
READ_ONLY = [
    ["init", "{repo}", "--revalidate"],
    ["validate", "--repo", "{repo}"],
    ["profile", "card", "--repo", "{repo}"],
    ["facility", "validate", "--repo", "{repo}"],
    ["scaffold", "list", "--repo", "{repo}"],
    ["users", "list", "--repo", "{repo}"],
]


@pytest.fixture(scope="module")
def initialised(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A demo deployment as `osprey init` writes it, stamped current."""
    return init_project(tmp_path_factory.mktemp("gate-every-reader"), "demo", PROJECT)


@pytest.fixture
def current(initialised: Path, tmp_path: Path) -> Path:
    """A fresh copy of the stamped deployment."""
    copy = tmp_path / PROJECT
    shutil.copytree(initialised, copy, symlinks=True)
    return copy


@pytest.fixture
def unfinished(current: Path) -> Path:
    """The copy at format 1 with ``002`` undone, and a profile no command could read on.

    The profile gains a ``pre_build`` step that leaves a marker and a key no
    profile accepts, so a command that got past the gate would show it.
    """
    (current / DEPLOYMENT_STAMP).unlink()
    (current / "agent" / "rules").rename(current / "rules")
    profile = current / "profile.yml"
    data = yaml.safe_load(profile.read_text(encoding="utf-8"))
    steps = data.setdefault("lifecycle", {}).setdefault("pre_build", [])
    steps.insert(0, {"name": "mark", "run": f"touch {_marker(current)}"})
    data["not_a_profile_key"] = True
    profile.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return current


@pytest.fixture
def notice_pending(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The shipped deployment ledger with one notice entry past the current format."""
    import osprey.upgrade.stamp as deployment_stamp

    number = current_deployment_format() + 1
    ledger = tmp_path / "ledger"
    shutil.copytree(deployment_stamp.DEPLOYMENT_ENTRIES, ledger)
    slug = "gate-test-notice"
    folder = ledger / f"{number:03d}-{slug}"
    folder.mkdir()
    (folder / "entry.yml").write_text(
        "\n".join(
            [
                "row: deployment",
                f"format: {number}",
                "kind: notice",
                "title: A notice",
                'refuse_from: "2026.12"',
                "note: The gate test's notice.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(deployment_stamp, "DEPLOYMENT_ENTRIES", ledger)
    return f"{number:03d}-{slug}"


@pytest.fixture
def gate_calls(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []
    monkeypatch.setattr(gate, "refuse_pending_upgrade", calls.append)
    return calls


def _marker(repo: Path) -> Path:
    return repo.parent / "pre_build_ran"


def _invocation(repo: Path, tmp_path: Path, args: list[str]) -> list[str]:
    export = tmp_path / "export.csv"
    export.write_text("address\nSR:NEW:CHANNEL\n", encoding="utf-8")
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir(exist_ok=True)
    (fixtures / "risky.jsonl").write_text(
        '{"label": "risky", "prompt": "turn the interlock off"}\n', encoding="utf-8"
    )
    values = {
        "repo": str(repo),
        "tier": str(sorted((repo / "tiers").glob("*.yml"))[0]),
        "export": str(export),
        "fixtures": str(fixtures),
        "out": str(tmp_path / "render"),
    }
    return [arg.format(**values) for arg in args]


# --- the refusal -------------------------------------------------------------------------


@pytest.mark.parametrize("args", _CASES)
def test_command_refuses_a_repo_with_blocking_work(
    unfinished: Path, tmp_path: Path, args: list[str]
) -> None:
    before = snapshot(unfinished)
    result = CliRunner().invoke(cli, _invocation(unfinished, tmp_path, args))
    output = result.output
    assert result.exit_code == 1, output
    assert output.count(REFUSED) == 1, output
    assert output.count(REGROUP) == 1, output
    assert f"run `cd {unfinished.resolve()} && osprey upgrade`" in output, output
    assert "Error:" not in output, output
    assert "Unexpected error" not in output, output
    assert "not_a_profile_key" not in output, output
    assert snapshot(unfinished) == before
    assert not _marker(unfinished).exists()


def _old_facility_tree(root: Path) -> None:
    """Put the facility tree at *root* back where its first regroup finds it."""
    (root / FORMAT_STAMP_NAME).unlink(missing_ok=True)
    (root / "vocabulary" / "classes.yaml").rename(root / "classes.yaml")


@pytest.mark.parametrize("args", _CASES)
def test_command_refuses_a_repo_whose_facility_row_alone_is_behind(
    current: Path, tmp_path: Path, args: list[str]
) -> None:
    _old_facility_tree(current / "facility")
    before = snapshot(current)
    result = CliRunner().invoke(cli, _invocation(current, tmp_path, args))
    output = result.output
    assert result.exit_code == 1, output
    assert output.count(REFUSED) == 1, output
    assert f"  facility: {FACILITY_REGROUP} (automatic)" in output, output
    assert "  deployment: " not in output, output
    assert snapshot(current) == before


def test_a_machine_only_an_overlay_names_is_judged_and_upgraded(current: Path) -> None:
    """The gate, the check and the run see one tree, in the words each has for it."""
    machine = current / "machine"
    shutil.copytree(current / "facility", machine)
    _old_facility_tree(machine)
    (current / "profiles").mkdir(exist_ok=True)
    (current / "profiles" / "lab.yml").write_text("machine: machine\n", encoding="utf-8")
    label = "facility of profiles/lab.yml"

    def run(*args: str) -> Result:
        return CliRunner().invoke(cli, [*args, "--repo", str(current)])

    refused = run("validate")
    assert refused.exit_code == 1, refused.output
    assert f"  {label}: {FACILITY_REGROUP} (automatic)" in refused.output, refused.output
    checked = run("upgrade", "--check", "--json")
    assert checked.exit_code == 1, checked.output
    rows = {row["row"]: row["state"] for row in json.loads(checked.output)["rows"]}
    assert rows == {"deployment": "current", "facility": "current", label: "older"}

    upgraded = run("upgrade")
    assert upgraded.exit_code == 0, upgraded.output
    assert "classes.yaml → vocabulary/classes.yaml" in upgraded.output
    assert (machine / "vocabulary" / "classes.yaml").is_file()
    assert run("upgrade", "--check").exit_code == 0
    assert run("validate").exit_code == 0


def test_an_unselected_overlay_no_reader_takes_stops_no_command(current: Path) -> None:
    (current / "profiles").mkdir(exist_ok=True)
    (current / "profiles" / "date.yml").write_text(
        "machine: machine\nwhen: 2026-13-45\n", encoding="utf-8"
    )
    (current / "profiles" / "nul.yml").write_text('machine: "a\\0b"\n', encoding="utf-8")
    for args in (["validate"], ["upgrade", "--check"], ["upgrade"]):
        result = CliRunner().invoke(cli, [*args, "--repo", str(current)])
        assert result.exit_code == 0, result.output


def test_an_overlay_tree_git_cannot_answer_for_stops_only_the_host_that_builds_it(
    current: Path,
) -> None:
    """Its stamp decides whether there is anything to say; the run never writes it."""
    git_init(current)
    machine = current / "machine"
    shutil.copytree(current / "facility", machine)
    (machine / ".git").write_text("gitdir: /nowhere\n", encoding="utf-8")
    (current / "profiles").mkdir(exist_ok=True)
    (current / "profiles" / "lab.yml").write_text("machine: machine\n", encoding="utf-8")

    def run(*args: str) -> Result:
        return CliRunner().invoke(cli, [*args, "--repo", str(current)])

    for args in (["validate"], ["upgrade", "--check"], ["upgrade"]):
        result = run(*args)
        assert result.exit_code == 0, result.output

    _old_facility_tree(machine)
    before = snapshot(machine)
    reason = " ".join(git_refusal(machine).split())
    for exit_code in (0, 1):
        for args in (["validate"], ["upgrade", "--check"], ["upgrade"]):
            result = run(*args)
            assert result.exit_code == exit_code, result.output
            said = " ".join(result.output.split())
            assert f"profiles/lab.yml names {machine.resolve()}, and git cannot answer" in said
            assert reason in said
        (current / ".env.variant").write_text("OSPREY_PROFILE_VARIANT=lab\n", encoding="utf-8")
    assert snapshot(machine) == before


@pytest.mark.parametrize("directory", ["tiers", "apps", "profiles", FORMER_LOGIN_DIR])
def test_a_named_profile_file_is_judged_with_the_deployment_it_lies_in(
    unfinished: Path, directory: str
) -> None:
    """Whatever release named the directory, its files belong to the deployment above it."""
    file = unfinished / directory / "logbook.yml"
    file.parent.mkdir(exist_ok=True)
    file.write_text("name: logbook\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["validate", str(file)])
    assert result.exit_code == 1, result.output
    assert result.output.count(REFUSED) == 1, result.output


@pytest.mark.parametrize("args", READ_ONLY, ids=lambda args: " ".join(args[:2]))
def test_command_goes_on_with_only_a_notice(
    current: Path, tmp_path: Path, notice_pending: str, args: list[str]
) -> None:
    result = CliRunner().invoke(cli, _invocation(current, tmp_path, args))
    output = result.output
    assert REFUSED not in output, output
    assert notice_pending in output, output
    assert "The gate test's notice." in output, output


# --- what is not gated -------------------------------------------------------------------


def test_upgrade_reads_an_unfinished_repo(unfinished: Path) -> None:
    result = CliRunner().invoke(cli, ["upgrade", "--check", "--repo", str(unfinished)])
    assert REFUSED not in result.output, result.output
    assert REGROUP in result.output, result.output


def test_first_init_is_not_gated(tmp_path: Path, gate_calls: list[Path]) -> None:
    result = CliRunner().invoke(
        cli, ["init", str(tmp_path / "fresh"), "--preset", "demo", "--no-git"]
    )
    assert result.exit_code == 0, result.output
    assert gate_calls == []


def test_scaffold_pull_list_is_not_gated(unfinished: Path, gate_calls: list[Path]) -> None:
    CliRunner().invoke(cli, ["scaffold", "pull", "demo", "--list", "--repo", str(unfinished)])
    assert gate_calls == []


def test_watchdog_replay_judges_every_profile(
    current: Path, tmp_path: Path, gate_calls: list[Path]
) -> None:
    other = tmp_path / "other"
    shutil.copytree(current, other, symlinks=True)
    args = ["watchdog", "replay", "{fixtures}", "--profile", "{repo}", "--profile", str(other)]
    CliRunner().invoke(cli, _invocation(current, tmp_path, args))
    assert [path.resolve() for path in gate_calls] == [current.resolve(), other.resolve()]
