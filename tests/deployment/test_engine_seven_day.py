"""The seven-day upload cutoff a staged engine declaration carries into the VA image.

:func:`osprey.deployment.engine_context.stage_engine_packages` writes the cutoff
to ``engine-packages/exclude-newer``; the VA Dockerfile's ``engine-build`` stage
and its engine-packages install layer read it from there. These tests run those
two ``RUN`` scripts as the Dockerfile ships them, on this host, with every
absolute path moved under a temporary directory:

- with recording stand-ins for ``uv``, ``pip`` and ``apt-get``, to show the
  staged cutoff reaches every resolution the build makes (the build
  requirements of a path package, the pins and their dependencies) with each
  carried distribution exempted by name;
- with the real ``uv``, offline and under a cutoff long before any declared
  artifact existed, to show a declared path package and declared wheels are
  built and installed all the same: the cutoff holds what the index serves,
  never what the declaration ships.

The cutoff is reused for an unchanged declaration, so the builder's cache holds.
The container case (a young pin refused by an index) lives in the image lane.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import osprey
from osprey.deployment import engine_context
from osprey.deployment.engine_context import CUTOFF_AGE, stage_engine_packages
from osprey_facility.engine_packages import DECLARATION_FILE, read_declaration

DOCKERFILE = (
    Path(osprey.__file__).parent / "templates" / "services" / "virtual_accelerator" / "Dockerfile"
)

#: The carried pins the image's engine-pins stage would hand the builder.
_CARRIED = "numpy==2.1.0\nscipy==1.14.1\n"

#: A cutoff before any artifact a test declares was written.
_ANCIENT = "2000-01-01T00:00:00Z"

_CUTOFF_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

#: A build backend in the package's own tree: building it needs nothing from an index.
_BACKEND = """\
import zipfile


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = "tao_engine-1.0-py3-none-any.whl"
    info = "tao_engine-1.0.dist-info"
    with zipfile.ZipFile(f"{wheel_directory}/{name}", "w") as wheel:
        wheel.writestr("tao_engine/__init__.py", "")
        wheel.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\\nName: tao-engine\\nVersion: 1.0\\n")
        wheel.writestr(
            f"{info}/WHEEL",
            "Wheel-Version: 1.0\\nGenerator: t\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n",
        )
        wheel.writestr(f"{info}/RECORD", "")
    return name
"""

_PYPROJECT = """\
[build-system]
requires = []
build-backend = "backend"
backend-path = ["."]

[project]
name = "tao-engine"
version = "1.0"
"""

_RECORDER = """\
#!{python}
import json, os, sys
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps({{
        "tool": os.path.basename(sys.argv[0]),
        "argv": sys.argv[1:],
        "pretend": {{k: v for k, v in os.environ.items() if k.startswith("SETUPTOOLS_SCM")}},
    }}) + "\\n")
"""


# --- the Dockerfile's two engine scripts ----------------------------------------------------


def _instructions() -> list[tuple[str, str]]:
    """``(keyword, body)`` per Dockerfile instruction, continuations joined as Docker does."""
    joined = DOCKERFILE.read_text().replace("\\\n", "")
    found = []
    for line in joined.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        keyword, _, body = stripped.partition(" ")
        found.append((keyword, body))
    return found


def _script(body: str) -> str:
    """The shell script of a ``RUN`` body, its ``--mount`` flags dropped."""
    return re.sub(r"^(?:--mount=\S+\s+)+", "", body.strip())


def _builder_script() -> str:
    stage = None
    runs = []
    for keyword, body in _instructions():
        if keyword == "FROM":
            stage = body.split(" AS ")[-1].strip() if " AS " in body else None
        elif keyword == "RUN" and stage == "engine-build":
            runs.append(body)
    assert runs, "the VA Dockerfile has no engine-build stage"
    return _script(runs[-1])


def _install_script() -> str:
    instructions = _instructions()
    for index, (keyword, body) in enumerate(instructions):
        if keyword == "COPY" and body.startswith("--from=engine-build /engine-out/"):
            following = [b for k, b in instructions[index + 1 :] if k == "RUN"]
            return _script(following[0])
    raise AssertionError("the VA Dockerfile installs nothing from engine-build")


_ABSOLUTE = re.compile(r"/opt/osprey-engine-packages|/opt/osprey|/engine-out|/tmp/")


class _Image:
    """The image's absolute paths, moved under *root*."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.engine_ctx = root / "tmp" / "engine-ctx"
        self.carried_pins = root / "tmp" / "engine-pins" / "carried-pins.txt"
        self.engine_out = root / "engine-out"
        self.installed = root / "opt-osprey-engine-packages"
        self.record = root / "opt-osprey" / "engine-packages.json"
        self.bin = root / "bin"
        self.log = root / "calls.jsonl"
        self.path: list[Path] = []
        self.bin.mkdir(parents=True)
        (root / "tmp").mkdir(exist_ok=True)

    def moved(self, script: str) -> str:
        targets = {
            "/opt/osprey-engine-packages": str(self.installed),
            "/opt/osprey": str(self.root / "opt-osprey"),
            "/engine-out": str(self.engine_out),
            "/tmp/": f"{self.root}/tmp/",
        }
        return _ABSOLUTE.sub(lambda match: targets[match.group(0)], script)

    def tool(self, name: str, *, real: str | None = None) -> None:
        """Put *name* on the image's PATH: a link to *real*, or a recorder."""
        target = self.bin / name
        if real is not None:
            target.symlink_to(real)
            return
        target.write_text(_RECORDER.format(python=sys.executable))
        target.chmod(0o755)

    def run(self, script: str, **env: str) -> subprocess.CompletedProcess[str]:
        base = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("UV_", "PIP_", "SETUPTOOLS_SCM", "VIRTUAL_ENV"))
        }
        path = os.pathsep.join([str(self.bin), *map(str, self.path), os.environ["PATH"]])
        base.update(PATH=path, STUB_LOG=str(self.log))
        base.update(env)
        return subprocess.run(
            ["/bin/sh", "-c", self.moved(script)],
            env=base,
            capture_output=True,
            text=True,
            timeout=300,
        )

    def calls(self, tool: str) -> list[dict]:
        if not self.log.exists():
            return []
        lines = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [line for line in lines if line["tool"] == tool]

    def copy_staged(self, staged: Path) -> None:
        """What ``COPY ... engine-package[s] /tmp/engine-ctx/`` and the pins COPY leave."""
        shutil.copytree(staged, self.engine_ctx)
        self.carried_pins.parent.mkdir(parents=True)
        self.carried_pins.write_text(_CARRIED)
        (self.engine_out / "wheels").mkdir(parents=True)

    def hand_over(self) -> None:
        """What ``COPY --from=engine-build /engine-out/ /opt/osprey-engine-packages/`` does."""
        shutil.copytree(self.engine_out, self.installed)


def _flag_values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg == flag]


# --- a declared tree ------------------------------------------------------------------------


def _wheel(folder: Path, name: str, version: str, requires: tuple[str, ...] = ()) -> Path:
    info = f"{name}-{version}.dist-info"
    path = folder / f"{name}-{version}-py3-none-any.whl"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += "".join(f"Requires-Dist: {requirement}\n" for requirement in requires)
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(f"{name}/__init__.py", "")
        wheel.writestr(f"{info}/METADATA", metadata)
        wheel.writestr(
            f"{info}/WHEEL",
            "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        wheel.writestr(f"{info}/RECORD", "")
    return path


def _tree(root: Path, *, pin: str | None = "pytao==0.4.1") -> Path:
    """A machine tree declaring a path package, a wheel that needs a second wheel, and a pin."""
    package = root / "engines" / "tao"
    (package / "tao_engine").mkdir(parents=True)
    (package / "tao_engine" / "__init__.py").write_text("")
    (package / "pyproject.toml").write_text(_PYPROJECT)
    (package / "backend.py").write_text(_BACKEND)
    _wheel(root / "wheels", "engine_a", "1.0", ("engine-b==2.0",))
    _wheel(root / "wheels", "engine_b", "2.0")
    lines = [
        "packages:",
        "  - path: engines/tao",
        "  - wheel: wheels/engine_a-1.0-py3-none-any.whl",
        "  - wheel: wheels/engine_b-2.0-py3-none-any.whl",
    ]
    if pin is not None:
        lines.append(f"  - requirement: {pin}")
    (root / DECLARATION_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / DECLARATION_FILE).write_text("\n".join(lines) + "\n")
    return root


def _stage(tmp_path: Path, tree: Path) -> engine_context.StagedEnginePackages:
    staged = stage_engine_packages(
        tmp_path / "context", read_declaration(tree), stamps=tmp_path / "stamps"
    )
    assert staged is not None
    return staged


@pytest.fixture
def staged(tmp_path: Path) -> engine_context.StagedEnginePackages:
    return _stage(tmp_path, _tree(tmp_path / "machine"))


# --- the cutoff reaches the builder stage ---------------------------------------------------


def test_the_staged_cutoff_holds_every_path_package_build(staged, tmp_path: Path) -> None:
    image = _Image(tmp_path / "image")
    for tool in ("uv", "pip", "apt-get"):
        image.tool(tool)
    image.tool("python", real=sys.executable)
    image.copy_staged(staged.path)

    done = image.run(_builder_script())
    assert done.returncode == 0, done.stderr

    builds = [call["argv"] for call in image.calls("uv") if call["argv"][:1] == ["build"]]
    assert len(builds) == 1, "one uv build per declared path package"
    argv = builds[0]
    assert _flag_values(argv, "--exclude-newer") == [staged.cutoff]
    exempted = _flag_values(argv, "--exclude-newer-package")
    assert sorted(exempted) == ["numpy=false", "scipy=false"]
    assert _flag_values(argv, "--build-constraints"), "the carried pins constrain the build"
    # The package itself is the staged source copy, never a name resolved from an index.
    assert argv[-1] == str(image.engine_ctx / "src" / "0-tao")


def test_the_builder_hands_the_install_layer_the_same_cutoff(staged, tmp_path: Path) -> None:
    image = _Image(tmp_path / "image")
    for tool in ("uv", "pip", "apt-get"):
        image.tool(tool)
    image.tool("python", real=sys.executable)
    image.copy_staged(staged.path)

    done = image.run(_builder_script())
    assert done.returncode == 0, done.stderr

    assert (image.engine_out / "exclude-newer").read_text() == staged.cutoff
    assert (image.engine_out / "digest").read_text() == staged.digest


def test_declared_wheels_pass_the_builder_untouched(staged, tmp_path: Path) -> None:
    image = _Image(tmp_path / "image")
    for tool in ("uv", "pip", "apt-get"):
        image.tool(tool)
    image.tool("python", real=sys.executable)
    image.copy_staged(staged.path)

    done = image.run(_builder_script())
    assert done.returncode == 0, done.stderr

    for name in ("engine_a-1.0-py3-none-any.whl", "engine_b-2.0-py3-none-any.whl"):
        assert (image.engine_out / "wheels" / name).read_bytes() == (
            staged.path / "wheels" / name
        ).read_bytes()
        assert not any(name in " ".join(call["argv"]) for call in image.calls("uv"))


# --- the cutoff reaches the install layer ---------------------------------------------------


def test_the_staged_cutoff_holds_the_pins_and_their_dependencies(staged, tmp_path: Path) -> None:
    image = _Image(tmp_path / "image")
    for tool in ("uv", "pip", "apt-get"):
        image.tool(tool)
    image.tool("python", real=sys.executable)
    image.copy_staged(staged.path)
    assert image.run(_builder_script()).returncode == 0
    image.hand_over()
    image.log.unlink()
    # The layer removes its work directory last; keep it to read the files it wrote.
    script = _install_script().replace('rm -rf "$work"', "true")
    assert 'rm -rf "$work"' in _install_script()

    done = image.run(script)
    assert done.returncode == 0, done.stderr

    installs = [
        call["argv"] for call in image.calls("uv") if call["argv"][:2] == ["pip", "install"]
    ]
    assert len(installs) == 1, "one resolution installs the whole declaration"
    argv = installs[0]
    # One resolution, one cutoff: the pins and everything they pull in.
    assert _flag_values(argv, "--exclude-newer") == [staged.cutoff]
    (pins,) = _flag_values(argv, "-r")
    assert Path(pins).read_text().split() == ["pytao==0.4.1"]
    # Every distribution the image carries is exempted by name, so its constraint holds.
    (constraint,) = _flag_values(argv, "--constraint")
    carried = {line.split("==")[0] for line in Path(constraint).read_text().split()}
    assert carried, "the image carries distributions"
    exempted = _flag_values(argv, "--exclude-newer-package")
    assert sorted(exempted) == sorted(f"{name}=false" for name in carried)


def test_declared_wheels_reach_the_install_as_local_files(staged, tmp_path: Path) -> None:
    image = _Image(tmp_path / "image")
    for tool in ("uv", "pip", "apt-get"):
        image.tool(tool)
    image.tool("python", real=sys.executable)
    image.copy_staged(staged.path)
    assert image.run(_builder_script()).returncode == 0
    image.hand_over()

    done = image.run(_install_script())
    assert done.returncode == 0, done.stderr
    argv = next(
        call["argv"] for call in image.calls("uv") if call["argv"][:2] == ["pip", "install"]
    )
    wheels = image.installed / "wheels"
    assert _flag_values(argv, "--find-links") == [str(wheels)]
    positional = [arg for arg in argv if arg.endswith(".whl")]
    assert positional == sorted(str(path) for path in wheels.glob("*.whl"))
    assert positional, "the declared wheels are installed by path"


# --- declared paths and wheels are not held to it (the real uv) -----------------------------


_UV = shutil.which("uv")
needs_uv = pytest.mark.skipif(_UV is None, reason="needs uv on PATH")


@needs_uv
def test_under_an_ancient_cutoff_declared_artifacts_still_build_and_install(
    tmp_path: Path,
) -> None:
    """Offline, with a cutoff before every artifact, the declaration installs whole.

    Nothing comes from an index, so the cutoff has nothing to refuse: the path
    package builds from its staged source and both wheels install, one found
    only through ``--find-links`` as the other's dependency.
    """
    staged = _stage(tmp_path, _tree(tmp_path / "machine", pin=None))
    (staged.path / "exclude-newer").write_text(_ANCIENT)
    venv = tmp_path / "venv"
    subprocess.run(
        [_UV, "venv", "-q", "--offline", "--python", sys.executable, str(venv)],
        check=True,
        capture_output=True,
    )
    image = _Image(tmp_path / "image")
    image.tool("uv", real=_UV)
    image.path.append(venv / "bin")
    for tool in ("pip", "apt-get"):
        image.tool(tool)
    image.copy_staged(staged.path)
    offline = {
        "UV_OFFLINE": "1",
        "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
        # UV_SYSTEM_PYTHON makes uv look past virtual environments for an
        # interpreter; naming this one keeps the install inside the test venv.
        "UV_PYTHON": str(venv / "bin" / "python"),
    }

    built = image.run(_builder_script(), **offline)
    assert built.returncode == 0, built.stderr
    assert (image.engine_out / "wheels" / "tao_engine-1.0-py3-none-any.whl").is_file()

    image.hand_over()
    installed = image.run(_install_script(), **offline)
    assert installed.returncode == 0, installed.stderr
    record = json.loads(image.record.read_text())
    assert record == {
        "digest": staged.digest,
        "distributions": ["engine-a", "engine-b", "tao-engine"],
    }


# --- the cutoff is reused for an unchanged declaration --------------------------------------


def _later(monkeypatch: pytest.MonkeyPatch, days: int) -> None:
    """Move this host's clock *days* forward, as the stamp fallback reads it."""

    class _Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(days=days)

    monkeypatch.setattr(engine_context, "datetime", _Later)


def test_a_stamped_cutoff_is_reused_for_an_unchanged_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = _tree(tmp_path / "machine")
    first = _stage(tmp_path, tree)
    assert first.cutoff_source == "stamp"
    stamped = datetime.strptime(first.cutoff, _CUTOFF_FORMAT).replace(tzinfo=UTC)
    assert abs(datetime.now(UTC) - CUTOFF_AGE - stamped) < timedelta(minutes=5)

    _later(monkeypatch, days=30)
    second = _stage(tmp_path, tree)

    assert second.cutoff == first.cutoff
    assert second.digest == first.digest
    assert (second.path / "exclude-newer").read_text() == first.cutoff


def test_a_changed_declaration_takes_a_new_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree = _tree(tmp_path / "machine")
    first = _stage(tmp_path, tree)

    _later(monkeypatch, days=30)
    (tree / DECLARATION_FILE).write_text(
        (tree / DECLARATION_FILE).read_text() + "  - requirement: other==1.0\n"
    )
    second = _stage(tmp_path, tree)

    assert second.cutoff != first.cutoff
    assert second.digest != first.digest


def _git(cwd: Path, when: datetime, *args: str) -> None:
    stamp = when.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        "GIT_AUTHOR_DATE": stamp,
        "GIT_COMMITTER_DATE": stamp,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "GIT_CONFIG_NOSYSTEM": "1",
        "HOME": str(cwd),
    }
    subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True, check=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_committed_cutoff_is_reused_across_later_unrelated_commits(tmp_path: Path) -> None:
    committed = datetime(2026, 11, 20, 12, 30, 15, tzinfo=UTC)
    tree = _tree(tmp_path / "machine")
    _git(tree, committed, "init", "-q", "-b", "main")
    _git(tree, committed, "add", "-A")
    _git(tree, committed, "commit", "-q", "-m", "declare")
    first = _stage(tmp_path, tree)

    (tree / "README").write_text("unrelated\n")
    _git(tree, committed + timedelta(days=9), "add", "-A")
    _git(tree, committed + timedelta(days=9), "commit", "-q", "-m", "unrelated")
    second = _stage(tmp_path, tree)

    assert first.cutoff_source == second.cutoff_source == "commit"
    assert first.cutoff == second.cutoff == (committed - CUTOFF_AGE).strftime(_CUTOFF_FORMAT)
    assert second.digest == first.digest
