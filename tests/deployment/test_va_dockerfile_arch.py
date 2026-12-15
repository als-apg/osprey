"""The VA service image builds natively on linux/amd64 and linux/arm64.

PyPI has every framework wheel the image needs on amd64. On arm64 it has none
for pcaspy (the Channel Access server) at the image's interpreter, so the
recipe's native-wheels stage's aarch64 branch builds it from its pinned sdist
against EPICS Base and PCAS compiled in the same stage, and hands the wheel to
the final stage through a find-links directory. Everything else without an arm64
wheel (p4p, the EPICS libraries under it, accelerator-toolbox) is a core
dependency and builds from source in the deps layer every Python service image
shares.

These are static pins on the template: what a native arm64 build depends on
is strings no amd64 build can falsify. The real arm64 build is proved by
building the image on an arm64 host and serving a channel from it.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from tests.deployment._pip_probe import APT_NOOP, run_body, stubbed_env
from tests.deployment._proxy_idiom import run_instructions

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "src/osprey/templates/services/virtual_accelerator/Dockerfile"

#: The floor lume-pva-apg's `ca` extra carries: 0.8.0's `SimplePV.writeNotify`
#: aborts the server on any asynchronous write.
PCASPY_FLOOR = SpecifierSet(">=0.8.1")
#: Every pinned download the native-wheels stage makes on aarch64, as `<NAME>_VERSION` and
#: `<NAME>_SHA256` ARG pairs.
PINNED_DOWNLOADS = ("EPICS_BASE", "PCAS", "PCASPY")
FIND_LINKS_DIR = "/opt/osprey-native-wheels"
SERVING_IMPORT = 'python -c "import pcaspy, p4p, lume_pva_apg.runner"'
#: The install that adds the extra, whose pcaspy is the one native wheel.
EXTRA_INSTALL = '"osprey-framework[virtual-accelerator]==$OSPREY_VERSION" --only-binary pcaspy'
#: The stage holding the image's dependency layers; the final image builds on it.
RUNTIME_STAGE = "va-runtime"
#: The install of the declared engine packages, in the final stage.
ENGINE_INSTALL = 'uv pip install --find-links "$ctx/wheels" --constraint "$work/carried.txt"'


def _stages(text: str) -> dict[str, str]:
    """Each named build stage's body, keyed by its `AS` name ('' for the last)."""
    parts = re.split(r"^FROM ", text, flags=re.M)[1:]
    stages = {}
    for part in parts:
        head, _, body = part.partition("\n")
        match = re.search(r"\sAS\s+(\S+)\s*$", head)
        stages[match.group(1) if match else ""] = f"FROM {head}\n{body}"
    return stages


def _aarch64_branch(stage: str) -> str:
    """The text of the native-wheels RUN's ``aarch64)`` branch."""
    return stage.split("    aarch64) \\\n", 1)[1].split("\n    *) \\\n", 1)[0]


@pytest.fixture
def text() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def test_no_stage_pins_a_platform(text: str) -> None:
    """A constant `--platform` on a FROM builds that platform everywhere, which
    on the other architecture means emulation."""
    assert not re.search(r"^FROM\s+--platform", text, flags=re.M), (
        "a FROM pins a platform; the VA image builds for the build's own platform"
    )
    assert "dpkg --print-architecture" not in text, "an architecture refusal is back"


def test_no_stage_pins_a_platform__mutation_pins_amd64(text: str) -> None:
    mutated = text.replace(
        "FROM ${OSPREY_BASE_REGISTRY}/library/python:3.11-slim AS va-base",
        "FROM --platform=linux/amd64 ${OSPREY_BASE_REGISTRY}/library/python:3.11-slim AS va-base",
    )
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="pins a platform"):
        test_no_stage_pins_a_platform(mutated)


#: Automatic platform ARGs some builders (docker 24's embedded BuildKit) leave
#: empty when they expand a stage name.
PLATFORM_ARG = re.compile(r"^ARG\s+(TARGET|BUILD)\w*", flags=re.M)


def test_no_stage_is_selected_by_a_build_arg(text: str) -> None:
    """Every FROM that does not pull an image names an earlier stage literally,
    and no platform ARG is declared, so the build reads no platform build arg."""
    preamble = text.split("\nFROM ", 1)[0]
    assert not PLATFORM_ARG.search(preamble), (
        "a platform ARG is declared before the first FROM; a stage is selected by a build arg"
    )
    stages: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("FROM "):
            continue
        words = [w for w in line.split()[1:] if not w.startswith("--")]
        base = words[0]
        if not base.startswith("${OSPREY_BASE_REGISTRY}/"):
            assert "$" not in base and base in stages, (
                f"{line!r}: a stage selected by a build arg, or not defined earlier"
            )
        if len(words) >= 3 and words[1].upper() == "AS":
            stages.add(words[2])


def test_no_stage_is_selected_by_a_build_arg__mutation_selects_by_targetarch(text: str) -> None:
    mutated = text.replace(
        'ARG OSPREY_BASE_REGISTRY="docker.io"',
        'ARG TARGETARCH\nARG OSPREY_BASE_REGISTRY="docker.io"',
        1,
    ).replace(
        "FROM va-base AS native-wheels\n", "FROM native-wheels-${TARGETARCH} AS native-wheels\n"
    )
    assert mutated.count("TARGETARCH") == 2, "mutation is stale"
    with pytest.raises(AssertionError, match="selected by a build arg"):
        test_no_stage_is_selected_by_a_build_arg(mutated)


def test_each_architecture_has_a_native_wheels_stage(text: str) -> None:
    """The runtime stage's wheels come from the one native-wheels stage, which
    reads the build's own architecture."""
    stages = _stages(text)
    assert "native-wheels" in stages, (
        f"missing the native-wheels stage; stages are {sorted(stages)}"
    )
    wheels = stages["native-wheels"]
    assert wheels.startswith("FROM va-base AS native-wheels\n")
    (run,) = run_instructions(wheels)
    assert '"$(uname -m)"' in run, "the native-wheels stage does not read the build's architecture"
    for branch in ("x86_64)", "aarch64)", "*)"):
        assert branch in run, f"the native-wheels stage has no {branch} branch"
    assert "exit 1" in run.split("*)", 1)[1], "an unknown architecture does not fail the build"
    runtime = stages[RUNTIME_STAGE]
    assert f"COPY --from=native-wheels /wheels/ {FIND_LINKS_DIR}/" in runtime, (
        "the runtime stage does not take the native wheels"
    )
    for var in ("PIP_FIND_LINKS", "UV_FIND_LINKS"):
        assert f"{var}={FIND_LINKS_DIR}" in runtime, f"{var} does not name the native wheels"
    assert runtime.index(FIND_LINKS_DIR) < runtime.index(EXTRA_INSTALL), (
        "the native wheels must be in place before the extra resolves"
    )


def test_each_architecture_has_a_native_wheels_stage__mutation_drops_uv_links(text: str) -> None:
    mutated = text.replace(f"    UV_FIND_LINKS={FIND_LINKS_DIR}", "    UV_UNUSED=1")
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="UV_FIND_LINKS does not name"):
        test_each_architecture_has_a_native_wheels_stage(mutated)


#: Tools the native-wheels RUN calls that the dispatch test replaces with a
#: stub logging its argv.
_LOGGED_TOOLS = ("apt-get", "curl", "sha256sum", "make", "perl", "cp", "nproc")


def _dispatch_stubs(log: Path, arch: str) -> dict[str, str]:
    """Stubs for the native-wheels RUN: ``uname`` prints *arch*, every other
    tool logs its argv; ``tar`` also leaves the ``configure`` directory its
    extraction would, and ``pip wheel`` leaves an aarch64 pcaspy wheel in its
    ``-w`` directory."""
    logged = f'printf "%s %s\\n" "$(basename "$0")" "$*" >> {shlex.quote(str(log))}\n'
    stubs = dict.fromkeys(_LOGGED_TOOLS, f"#!/bin/sh\n{logged}exit 0\n")
    stubs["uname"] = f"#!/bin/sh\necho {arch}\n"
    stubs["tar"] = (
        f"#!/bin/sh\n{logged}"
        'prev=""\nfor a in "$@"; do [ "$prev" = -C ] && mkdir -p "$a/configure"; prev="$a"; done\n'
        "exit 0\n"
    )
    stubs["pip"] = (
        f"#!/bin/sh\n{logged}"
        '[ "$1" = wheel ] || exit 0\n'
        'prev=""\nfor a in "$@"; do\n'
        '  [ "$prev" = -w ] && touch "$a/pcaspy-0.8.1-cp311-cp311-linux_aarch64.whl"\n'
        '  prev="$a"\ndone\n'
        "exit 0\n"
    )
    return stubs


@pytest.mark.parametrize(
    ("arch", "targetarch"),
    [("x86_64", None), ("x86_64", ""), ("aarch64", None), ("riscv64", None)],
    ids=["x86_64", "x86_64-empty-TARGETARCH", "aarch64", "riscv64"],
)
def test_the_native_wheels_stage_dispatches_on_the_build_architecture(
    text: str, tmp_path: Path, arch: str, targetarch: str | None
) -> None:
    """The stage's RUN picks its branch from ``uname -m`` alone: with
    ``TARGETARCH`` absent or empty it builds what that architecture needs, and
    an unknown architecture fails naming itself."""
    (run,) = run_instructions(_stages(text)["native-wheels"])
    wheels, native = tmp_path / "wheels", tmp_path / "native"
    body = run.removeprefix("RUN ").replace("/tmp/native", str(native))
    body = body.replace("/wheels", str(wheels))
    log = tmp_path / "calls.log"
    env = stubbed_env(tmp_path, _dispatch_stubs(log, arch))
    env.pop("TARGETARCH", None)
    if targetarch is not None:
        env["TARGETARCH"] = targetarch
    result = run_body(body, env)
    calls = [line.split(" ", 1) for line in log.read_text().splitlines()] if log.exists() else []
    tools = [tool for tool, *_ in calls]
    if arch == "x86_64":
        assert result.returncode == 0, f"{result.stdout}{result.stderr}"
        assert wheels.is_dir() and not any(wheels.iterdir()), "x86_64 must leave /wheels empty"
        assert not {"apt-get", "curl", "make"} & set(tools), f"x86_64 built something: {calls}"
    elif arch == "aarch64":
        assert result.returncode == 0, f"{result.stdout}{result.stderr}"
        assert tools.count("curl") == 2 and tools.count("make") == 2, calls
        pip_wheels = [argv for tool, argv in calls if tool == "pip" and argv.startswith("wheel ")]
        assert len(pip_wheels) == 1 and "--require-hashes" in pip_wheels[0], calls
    else:
        assert result.returncode != 0, "an unknown architecture must fail the build"
        assert arch in result.stderr, f"the failure does not name {arch}: {result.stderr!r}"


def test_the_arm64_stage_pulls_only_pinned_checked_downloads(text: str) -> None:
    """Every tarball and sdist is pinned by version and checked by sha256."""
    stage = _stages(text)["native-wheels"]
    arm = _aarch64_branch(stage)
    for name in PINNED_DOWNLOADS:
        assert re.search(rf"^ARG {name}_VERSION=\S+$", stage, flags=re.M), (
            f"{name} has no pinned version"
        )
        assert re.search(rf"^ARG {name}_SHA256=[0-9a-f]{{64}}$", stage, flags=re.M), (
            f"{name} has no sha256 pin"
        )
    assert arm.count("| sha256sum -c -") == 2, "EPICS Base and PCAS must each be checked"
    for name in ("EPICS_BASE", "PCAS"):
        assert f"${{{name}_VERSION}}" in arm, f"the {name} download ignores its pin"
    assert "--require-hashes" in arm and "--no-binary pcaspy " in arm, (
        "the pcaspy sdist must be built from source under pip's hash mode"
    )
    pcaspy = re.search(r"^ARG PCASPY_VERSION=(\S+)$", stage, flags=re.M)
    assert pcaspy and Version(pcaspy.group(1)) in PCASPY_FLOOR, (
        f"pcaspy must keep the {PCASPY_FLOOR} floor"
    )


def test_the_arm64_stage_pulls_only_pinned__mutation_unchecked_tarball(text: str) -> None:
    mutated = text.replace(
        '    echo "${PCAS_SHA256}  /tmp/native/pcas.tar.gz" | sha256sum -c -; \\\n', "", 1
    )
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="each be checked"):
        test_the_arm64_stage_pulls_only_pinned_checked_downloads(mutated)


def test_the_arm64_stage_pulls_only_pinned__mutation_pcaspy_below_floor(text: str) -> None:
    mutated = re.sub(r"^ARG PCASPY_VERSION=\S+$", "ARG PCASPY_VERSION=0.8.0", text, flags=re.M)
    with pytest.raises(AssertionError, match="floor"):
        test_the_arm64_stage_pulls_only_pinned_checked_downloads(mutated)


def test_the_image_refuses_to_build_without_its_serving_stack(text: str) -> None:
    """A marker that does not admit the platform installs nothing and raises
    nothing, so the build itself must import the servers it ships."""
    final = _stages(text)[""]
    assert SERVING_IMPORT in final, "the image never checks its serving stack imports"
    assert (
        text.index("--force-reinstall")
        < text.index(ENGINE_INSTALL)
        < text.index(SERVING_IMPORT)
        < text.index("CMD ")
    ), (
        "the serving-stack check must follow the wheel overlay and the engine packages "
        "and precede the CMD"
    )


def test_the_image_refuses_to_build_without__mutation_drops_the_check(text: str) -> None:
    mutated = text.replace(SERVING_IMPORT, 'python -c "import json"')
    with pytest.raises(AssertionError, match="never checks"):
        test_the_image_refuses_to_build_without_its_serving_stack(mutated)


# ── Engine packages ──────────────────────────────────────────────────────────
#
# A facility that declares engine packages has them staged in the build
# context as engine-packages/ (osprey.deployment.engine_context). The
# engine-build stage compiles them against what the runtime stage carries
# (carried-pins.txt, from the engine-pins stage), and one layer of the final
# image, after the wheel overlay, installs them under the carried freeze as
# constraints and the declaration's upload-time cutoff. The RUN bodies are run
# here under dash; the install layer with the real pinned uv against a local
# index that reports upload times.

ENGINE_PINS_STAGE = "engine-pins"
ENGINE_BUILD_STAGE = "engine-build"
#: The anchored copy of the staged directory: the anchor keeps the glob matching
#: when nothing is staged.
ENGINE_CONTEXT_COPY = "COPY .osprey-layer-anchor engine-package[s] /tmp/engine-ctx/"
#: The builder's only stage input besides the context.
CARRIED_PINS_COPY = "COPY --from=engine-pins /carried-pins.txt /tmp/engine-pins/carried-pins.txt"
ENGINE_OUTPUT_COPY = "COPY --from=engine-build /engine-out/ /opt/osprey-engine-packages/"
ENGINE_RECORD = "/opt/osprey/engine-packages.json"
#: The installer every layer of the recipe pins.
UV_PIN = re.compile(r'pip install "uv==([^"]+)"')
#: The build args that reach the builder: the site's package-index settings.
SITE_INDEX_ARGS = {"PIP_NO_PROXY", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL"}


def _run_bodies_of(stage: str) -> list[str]:
    return [run.removeprefix("RUN ") for run in run_instructions(stage)]


def _stage_body(text: str, stage: str, needle: str) -> str:
    """The one RUN body of *stage* containing *needle*."""
    (body,) = [body for body in _run_bodies_of(_stages(text)[stage]) if needle in body]
    return body


def test_the_engine_stages_sit_after_every_dependency_layer(text: str) -> None:
    """engine-pins reads the runtime stage, which ends with the wheel overlay;
    the builder starts from va-base; the final image installs the engines on
    the runtime stage, after the overlay, and only then checks its serving stack."""
    stages = _stages(text)
    for name in (RUNTIME_STAGE, ENGINE_PINS_STAGE, ENGINE_BUILD_STAGE, ""):
        assert name in stages, f"missing stage {name or '(final)'!r}; stages are {sorted(stages)}"
    runtime = stages[RUNTIME_STAGE]
    assert EXTRA_INSTALL in runtime and "--force-reinstall" in runtime, (
        "the runtime stage does not end with the extra and the wheel overlay"
    )
    assert stages[ENGINE_PINS_STAGE].startswith(f"FROM {RUNTIME_STAGE} AS {ENGINE_PINS_STAGE}\n"), (
        "engine-pins does not read the runtime stage's dependency layers"
    )
    assert stages[ENGINE_BUILD_STAGE].startswith(f"FROM va-base AS {ENGINE_BUILD_STAGE}\n"), (
        "engine-build does not start from va-base"
    )
    final = stages[""]
    assert final.startswith(f"FROM {RUNTIME_STAGE}\n"), "the final image is not the runtime stage"
    assert ENGINE_OUTPUT_COPY in final, "the final image does not take engine-build's output"
    assert (
        final.index(ENGINE_OUTPUT_COPY)
        < final.index(ENGINE_INSTALL)
        < final.index(SERVING_IMPORT)
        < final.index("CMD ")
    ), "the engine install layer must follow its COPY and precede the serving check"


def test_the_engine_stages_sit_after__mutation_pins_from_va_base(text: str) -> None:
    mutated = text.replace(
        f"FROM {RUNTIME_STAGE} AS {ENGINE_PINS_STAGE}\n", f"FROM va-base AS {ENGINE_PINS_STAGE}\n"
    )
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="engine-pins does not read"):
        test_the_engine_stages_sit_after_every_dependency_layer(mutated)


def test_the_engine_stages_sit_after__mutation_install_before_the_copy(text: str) -> None:
    final = text.rindex(f"\nFROM {RUNTIME_STAGE}\n")
    mutated = text[:final] + text[final:].replace(f"{ENGINE_OUTPUT_COPY}\n", "", 1).replace(
        "# ── Serving", "", 1
    )
    mutated = mutated.replace(SERVING_IMPORT, f"{SERVING_IMPORT}\nZZ", 1).replace(
        "\nZZ", f"\n{ENGINE_OUTPUT_COPY}", 1
    )
    assert mutated.count(ENGINE_OUTPUT_COPY) == 1 and mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="must follow its COPY"):
        test_the_engine_stages_sit_after_every_dependency_layer(mutated)


def test_the_builder_reads_only_the_engine_packages_and_the_carried_pins(text: str) -> None:
    """The builder's cache key is the staged directory, carried-pins.txt (by
    content) and va-base: no OSPREY version reaches it, so a release that
    leaves the carried pins unchanged never recompiles the engines."""
    stage = _stages(text)[ENGINE_BUILD_STAGE]
    copies = [line for line in stage.splitlines() if line.startswith(("COPY", "ADD"))]
    assert copies == [ENGINE_CONTEXT_COPY, CARRIED_PINS_COPY], (
        f"the builder takes other inputs than engine-packages/ and carried-pins.txt: {copies}"
    )
    args = set(re.findall(r"^ARG\s+(\w+)", stage, flags=re.M))
    assert args <= SITE_INDEX_ARGS, f"the builder declares build args beyond the site index: {args}"


def test_the_builder_reads_only__mutation_osprey_version_arg(text: str) -> None:
    mutated = text.replace(
        f"FROM va-base AS {ENGINE_BUILD_STAGE}\n",
        f'FROM va-base AS {ENGINE_BUILD_STAGE}\nARG OSPREY_VERSION=""\n',
    )
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="build args beyond the site index"):
        test_the_builder_reads_only_the_engine_packages_and_the_carried_pins(mutated)


def test_the_builder_reads_only__mutation_copies_the_lock(text: str) -> None:
    mutated = text.replace(
        f"{CARRIED_PINS_COPY}\n",
        f"{CARRIED_PINS_COPY}\nCOPY .osprey-layer-anchor osprey-lock-constraints.tx[t] /tmp/x/\n",
    )
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="takes other inputs"):
        test_the_builder_reads_only_the_engine_packages_and_the_carried_pins(mutated)


def test_every_engine_packages_copy_is_anchored(text: str) -> None:
    """A COPY of a path that does not exist fails the build, and a context with
    nothing declared has no engine-packages/, so every COPY from the context
    that reaches it matches the anchor too — and names only the directory: a
    glob below a missing directory fails even beside the anchor."""
    copies = [
        line
        for line in text.splitlines()
        if line.startswith("COPY") and "--from=" not in line and "engine-package" in line
    ]
    assert copies, "no COPY takes the staged engine packages"
    for line in copies:
        assert line == ENGINE_CONTEXT_COPY, f"an engine-packages COPY is not anchored: {line!r}"


def test_every_engine_packages_copy__mutation_unanchored(text: str) -> None:
    mutated = text.replace(ENGINE_CONTEXT_COPY, "COPY engine-packages/ /tmp/engine-ctx/")
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="not anchored"):
        test_every_engine_packages_copy_is_anchored(mutated)


def test_the_engine_layers_pin_the_recipe_uv(text: str) -> None:
    """The builder and the install layer run the uv every other layer runs."""
    pins = set(UV_PIN.findall(text))
    assert len(pins) == 1, f"the recipe pins more than one uv: {pins}"
    for stage, needle in ((ENGINE_BUILD_STAGE, "uv build"), ("", ENGINE_INSTALL)):
        assert UV_PIN.search(_stage_body(text, stage, needle)), f"{stage or 'final'}: no pinned uv"


# --- running the bodies ----------------------------------------------------------------------

#: A log-every-call stub: one line per call, its argv.
_LOGGING_STUB = '#!/bin/sh\nprintf "%s\\n" "$(basename "$0") $*" >> {log}\nexit 0\n'


def _sandboxed(body: str, paths: dict[str, Path]) -> str:
    """*body* with each image path replaced by a temp path, longest first."""
    for path in sorted(paths, key=len, reverse=True):
        body = body.replace(path, str(paths[path]))
    return body


def _python_stub(python: str) -> str:
    return f'#!/bin/sh\nexec {shlex.quote(python)} "$@"\n'


def _declaration(ctx: Path, packages: list[dict], *, cutoff: str, digest: str) -> None:
    """Stage engine-packages/ as osprey.deployment.engine_context lays it out."""
    ctx.mkdir(parents=True, exist_ok=True)
    (ctx / ".osprey-layer-anchor").write_text("")
    document = {"source": "simulation/engines.yaml", "packages": packages}
    (ctx / "declaration.json").write_text(json.dumps(document))
    (ctx / "exclude-newer").write_text(cutoff)
    (ctx / "digest").write_text(digest)


def _builder(
    text: str,
    tmp_path: Path,
    *,
    staged: list[dict] | None,
    carried: str = "numpy==2.1.3\nscipy==1.14.1\n",
    uv: str | None = None,
    index_url: str = "",
    source: dict[str, str] | None = None,
):
    """Run the builder's RUN with apt-get and pip logging, and uv logging unless
    *uv* replaces it; *source* fills the staged path package's directory and
    *index_url* is the site's index. Return (result, log, out)."""
    body = _stage_body(text, ENGINE_BUILD_STAGE, "uv build")
    ctx, pins, out = tmp_path / "ctx", tmp_path / "pins", tmp_path / "out"
    pins.mkdir()
    (pins / "carried-pins.txt").write_text(carried)
    (out / "wheels").mkdir(parents=True)
    ctx.mkdir()
    (ctx / ".osprey-layer-anchor").write_text("")
    if staged is not None:
        _declaration(ctx, staged, cutoff="2026-11-01T00:00:00Z", digest="d" * 64)
        (ctx / "src" / "0-my_engine").mkdir(parents=True)
        for file, content in (source or {}).items():
            (ctx / "src" / "0-my_engine" / file).write_text(content)
        (ctx / "wheels").mkdir()
        (ctx / "wheels" / "vendor_engine-1.0-py3-none-any.whl").write_text("wheel")
    log = tmp_path / "calls.log"
    logging = _LOGGING_STUB.format(log=shlex.quote(str(log)))
    uv = uv or (
        "#!/bin/sh\n"
        f'printf "%s\\n" "uv $* PRETEND=$SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MY_ENGINE '
        f'GENERIC=${{SETUPTOOLS_SCM_PRETEND_VERSION:-}}" >> {shlex.quote(str(log))}\n'
        "exit 0\n"
    )
    env = stubbed_env(
        tmp_path,
        {"apt-get": logging, "pip": logging, "uv": uv, "python": _python_stub(sys.executable)},
        PIP_NO_PROXY="",
        PIP_INDEX_URL=index_url,
        PIP_EXTRA_INDEX_URL="",
    )
    rewritten = _sandboxed(
        body,
        {
            "/tmp/engine-ctx": ctx,
            "/tmp/engine-pins": pins,
            "/engine-out": out,
            "/tmp/engine-": tmp_path / "scratch-",
        },
    )
    return run_body(rewritten, env), log, out


def test_with_nothing_staged_the_builder_runs_nothing(text: str, tmp_path: Path) -> None:
    result, log, out = _builder(text, tmp_path, staged=None)
    assert result.returncode == 0, result.stderr
    assert not log.exists(), f"the builder ran tools with nothing staged: {log.read_text()}"
    assert sorted(p.name for p in out.iterdir()) == ["wheels"]
    assert not any((out / "wheels").iterdir())


def test_the_builder_builds_each_path_package_against_the_carried_pins(
    text: str, tmp_path: Path
) -> None:
    staged = [
        {
            "form": "path",
            "spec": "engines/my_engine",
            "name": "my.engine",
            "version": "1.2.post3",
            "src": "src/0-my_engine",
            "system": {"build": ["libgsl-dev"], "run": ["libgsl27"]},
        },
        {
            "form": "wheel",
            "spec": "wheels/vendor_engine-1.0-py3-none-any.whl",
            "file": "wheels/vendor_engine-1.0-py3-none-any.whl",
            "system": {"build": [], "run": []},
        },
        {"form": "requirement", "spec": "helper==2.0", "system": {"build": [], "run": []}},
    ]
    result, log, out = _builder(text, tmp_path, staged=staged)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = log.read_text().splitlines()
    (apt,) = [c for c in calls if c.startswith("apt-get install")]
    assert "libgsl-dev" in apt.split() and "build-essential" in apt.split()
    assert any(c.startswith("pip install uv==") for c in calls), calls
    (build,) = [shlex.split(c) for c in calls if c.startswith("uv build")]
    assert "--wheel" in build, build
    assert build[build.index("--exclude-newer") + 1] == "2026-11-01T00:00:00Z"
    for name in ("numpy", "scipy"):
        assert f"{name}=false" in build, f"the carried {name} is not exempt from the cutoff"
    constraints = Path(build[build.index("--build-constraints") + 1])
    assert not constraints.exists(), "the builder's scratch constraints were left behind"
    assert any(a.endswith("/ctx/src/0-my_engine") for a in build), build
    # setuptools-scm reads the per-distribution variable, its name normalised;
    # hatch-vcs and meson-through-setuptools-scm read only the generic one.
    assert "PRETEND=1.2.post3" in build and "GENERIC=1.2.post3" in build, build
    assert (out / "wheels" / "vendor_engine-1.0-py3-none-any.whl").read_text() == "wheel"
    for name in ("declaration.json", "exclude-newer", "digest"):
        assert (out / name).is_file(), f"{name} did not reach the install layer"
    assert not (tmp_path / "ctx").exists(), "the staged context was left in the builder"


def test_the_builder_build_constraints_are_the_carried_pins(text: str) -> None:
    """The build constraints are carried-pins.txt (plus the setuptools_dso floor
    every layer carries) — what compiled engines build against."""
    body = _stage_body(text, ENGINE_BUILD_STAGE, "uv build")
    assert (
        "{ cat /tmp/engine-pins/carried-pins.txt; printf 'setuptools-dso>=2.12.4\\n'; }"
        " > /tmp/engine-build-constraints.txt" in body
    )
    assert "--build-constraints /tmp/engine-build-constraints.txt" in body


def test_the_carried_pins_leave_out_osprey_and_the_installer(text: str, tmp_path: Path) -> None:
    """carried-pins.txt holds every distribution but OSPREY's own and pip,
    setuptools and wheel, canonically named, sorted."""
    (body,) = _run_bodies_of(_stages(text)[ENGINE_PINS_STAGE])
    site = tmp_path / "site"
    for name, version in (
        ("NumPy", "2.1.3"),
        ("osprey-framework", "1.0.dev3"),
        ("osprey_connectors", "1.0"),
        ("pip", "24.0"),
        ("Ruamel.Yaml", "0.18.6"),
    ):
        info = site / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    python = (
        "#!/bin/sh\n"
        f'exec {shlex.quote(sys.executable)} -S -c "import sys; '
        f"sys.path[:] = [{str(site)!r}] + [p for p in sys.path if 'site-packages' not in p]; "
        'exec(sys.argv[2])" "$@"\n'
    )
    env = stubbed_env(tmp_path, {"python": python})
    rewritten = body.replace("/carried-pins.txt", str(tmp_path / "carried-pins.txt"))
    result = run_body(rewritten, env)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "carried-pins.txt").read_text() == "numpy==2.1.3\nruamel-yaml==0.18.6\n"


# --- the real installer ------------------------------------------------------------------------

#: The declaration's cutoff in these cases; older than the carried release.
CUTOFF = "2026-11-01T00:00:00Z"


def _wheel(where: Path, name: str, version: str, requires: tuple[str, ...] = ()) -> Path:
    """A minimal pure-Python wheel of *name* at *version* requiring *requires*."""
    info = f"{name}-{version}.dist-info"
    files = {
        f"{name}/__init__.py": "",
        f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        + "".join(f"Requires-Dist: {r}\n" for r in requires),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\n"
        "Tag: py3-none-any\n",
    }
    record = []
    path = where / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for file, content in files.items():
            archive.writestr(file, content)
            sha = hashlib.sha256(content.encode()).digest()
            b64 = base64.urlsafe_b64encode(sha).rstrip(b"=").decode()
            record.append(f"{file},sha256={b64},{len(content)}")
        archive.writestr(f"{info}/RECORD", "\n".join([*record, f"{info}/RECORD,,"]) + "\n")
    return path


class _UploadTimeIndex:
    """A local simple index (PEP 691 JSON) that reports each file's upload time."""

    def __init__(self, root: Path) -> None:
        self.files = root / "files"
        self.files.mkdir(parents=True)
        self.projects: dict[str, list[dict]] = {}
        index = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def do_HEAD(self) -> None:
                self.send_response(405)
                self.end_headers()

            def do_GET(self) -> None:
                parts = self.path.strip("/").split("/")
                if parts[0] == "simple" and len(parts) == 2 and parts[1] in index.projects:
                    body = json.dumps(
                        {
                            "meta": {"api-version": "1.1"},
                            "name": parts[1],
                            "versions": [],
                            "files": index.projects[parts[1]],
                        }
                    ).encode()
                    kind = "application/vnd.pypi.simple.v1+json"
                elif parts[0] == "files" and (index.files / parts[-1]).is_file():
                    body = (index.files / parts[-1]).read_bytes()
                    kind = "application/octet-stream"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/simple"

    def publish(self, name: str, version: str, uploaded: str, requires: tuple[str, ...] = ()):
        path = _wheel(self.files, name, version, requires)
        self.projects.setdefault(name, []).append(
            {
                "filename": path.name,
                "url": f"/files/{path.name}",
                "hashes": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                "upload-time": uploaded,
            }
        )


def _uv_version(uv: str) -> str | None:
    words = subprocess.run([uv, "--version"], capture_output=True, text=True).stdout.split()
    return words[1] if len(words) > 1 else None


@pytest.fixture(scope="session")
def uv(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The real uv, at the version the recipe pins: the one on PATH when it is
    that version, else that version installed from the package index into a
    session venv. Under CI a uv that cannot be had fails the case rather than
    skipping it, so the cutoff cases always run there."""
    (pinned,) = set(UV_PIN.findall(DOCKERFILE.read_text(encoding="utf-8")))
    found = shutil.which("uv")
    if found is not None and _uv_version(found) == pinned:
        return found
    venv = tmp_path_factory.mktemp("pinned-uv") / "venv"
    env = {**os.environ, "UV_NO_CONFIG": "1"}
    if found is not None:
        steps = [
            [found, "venv", "-q", "--python", sys.executable, str(venv)],
            [
                found,
                "pip",
                "install",
                "-q",
                "--python",
                str(venv / "bin" / "python"),
                f"uv=={pinned}",
            ],
        ]
    else:
        steps = [
            [sys.executable, "-m", "venv", str(venv)],
            [str(venv / "bin" / "python"), "-m", "pip", "install", "-q", f"uv=={pinned}"],
        ]
    for step in steps:
        done = subprocess.run(step, capture_output=True, text=True, env=env)
        if done.returncode != 0:
            why = f"cannot install the recipe's uv {pinned}: {done.stderr.strip()}"
            if os.environ.get("CI"):
                pytest.fail(why)
            pytest.skip(why)
    provisioned = str(venv / "bin" / "uv")
    assert _uv_version(provisioned) == pinned, provisioned
    return provisioned


@pytest.fixture
def index(tmp_path: Path):
    """carried 1.0 newer than the cutoff; young 1.0 before it and 2.0 after;
    onlyyoung only after it; carried 1.1 for the moved-carried case."""
    served = _UploadTimeIndex(tmp_path / "index")
    served.publish("carried", "1.0", "2026-11-20T00:00:00Z")
    served.publish("carried", "1.1", "2026-10-01T00:00:00Z")
    served.publish("young", "1.0", "2026-10-01T00:00:00Z")
    served.publish("young", "2.0", "2026-11-20T00:00:00Z")
    served.publish("onlyyoung", "1.0", "2026-11-25T00:00:00Z")
    yield served
    served.server.shutdown()


def _install_layer(text, tmp_path, uv, index, *, requires, uv_stub=None):
    """Run the final image's engine install RUN with the real uv on a venv that
    carries ``carried==1.0``; the declaration is one wheel requiring *requires*.

    Returns ``(result, record path, venv python)``.
    """
    body = _stage_body(text, "", ENGINE_INSTALL)
    venv = tmp_path / "venv"
    base_env = {**os.environ, "UV_NO_CONFIG": "1", "UV_CACHE_DIR": str(tmp_path / "uv-cache")}
    subprocess.run(
        [uv, "venv", "-q", "--python", sys.executable, str(venv)], check=True, env=base_env
    )
    python = venv / "bin" / "python"
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "-q",
            "--python",
            str(python),
            "--default-index",
            index.url,
            "carried==1.0",
        ],
        check=True,
        env=base_env,
    )
    ctx = tmp_path / "engine-packages"
    (ctx / "wheels").mkdir(parents=True)
    wheel = _wheel(ctx / "wheels", "engine_pkg", "0.1", requires)
    packages = [
        {
            "form": "wheel",
            "spec": f"wheels/{wheel.name}",
            "file": f"wheels/{wheel.name}",
            "system": {"build": [], "run": []},
        },
    ]
    _declaration(ctx, packages, cutoff=CUTOFF, digest="ab" * 32)
    opt = tmp_path / "opt-osprey"
    opt.mkdir()
    stubs = {"apt-get": APT_NOOP, "pip": "#!/bin/sh\nexit 0\n", "python": _python_stub(str(python))}
    if uv_stub is not None:
        stubs["uv"] = uv_stub
    env = stubbed_env(
        tmp_path,
        stubs,
        PIP_NO_PROXY="",
        PIP_INDEX_URL=index.url,
        PIP_EXTRA_INDEX_URL="",
        UV_NO_CONFIG="1",
        UV_CACHE_DIR=str(tmp_path / "uv-cache"),
        UV_PYTHON=str(python),
    )
    if uv_stub is None:
        env["PATH"] = f"{env['PATH']}{os.pathsep}{Path(uv).parent}"
    rewritten = _sandboxed(
        body,
        {
            "/opt/osprey-engine-packages": ctx,
            "/opt/osprey": opt,
            "/tmp/engine-install": tmp_path / "work",
        },
    )
    return run_body(rewritten, env), opt / "engine-packages.json", python


def _installed(python: Path) -> dict[str, str]:
    listed = subprocess.run(
        [
            str(python),
            "-c",
            "from importlib.metadata import distributions as d; "
            "print('\\n'.join(f'{x.metadata[\"Name\"]}=={x.version}' for x in d()))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return dict(line.split("==", 1) for line in listed)


def test_a_carried_release_newer_than_the_cutoff_still_resolves(text, tmp_path, uv, index):
    """The declaration's wheel needs the carried distribution, released after
    the cutoff, and an unpinned dependency with releases on both sides of it:
    the install keeps the carried release and takes the dependency's release
    from before the cutoff."""
    result, record, python = _install_layer(
        text, tmp_path, uv, index, requires=("carried", "young")
    )
    assert result.returncode == 0, result.stdout + result.stderr
    installed = _installed(python)
    assert installed["carried"] == "1.0" and installed["young"] == "1.0", installed
    assert json.loads(record.read_text()) == {
        "distributions": ["engine-pkg", "young"],
        "digest": "ab" * 32,
    }
    assert not (tmp_path / "work").exists(), "the layer's scratch was left in the image"


def test_a_young_unpinned_dependency_is_refused(text, tmp_path, uv, index):
    """A dependency the declaration newly pulls in with no release before the
    cutoff fails the layer, naming the cutoff, and writes no record."""
    result, record, _ = _install_layer(text, tmp_path, uv, index, requires=("onlyyoung",))
    assert result.returncode != 0, "a dependency newer than the cutoff was installed"
    assert "onlyyoung" in result.stderr and "exclude-newer" in result.stderr, result.stderr
    assert not record.exists()


def test_a_moved_carried_distribution_fails_naming_both_versions(text, tmp_path, uv, index):
    """Should the install move a carried distribution anyway, the layer fails
    naming the carried and the installed version."""
    moving = (
        "#!/bin/sh\n"
        '[ "$1" = pip ] || exit 1\n'
        f"exec {shlex.quote(uv)} pip install --default-index {index.url} --reinstall carried==1.1\n"
    )
    result, record, _ = _install_layer(
        text, tmp_path, uv, index, requires=("carried",), uv_stub=moving
    )
    assert result.returncode != 0
    assert "carried 1.0 -> 1.1" in result.stderr, result.stderr
    assert not record.exists()


def test_with_nothing_staged_the_install_layer_runs_nothing(text: str, tmp_path: Path) -> None:
    body = _stage_body(text, "", ENGINE_INSTALL)
    ctx = tmp_path / "engine-packages"
    (ctx / "wheels").mkdir(parents=True)
    opt = tmp_path / "opt-osprey"
    opt.mkdir()
    log = tmp_path / "calls.log"
    logging = _LOGGING_STUB.format(log=shlex.quote(str(log)))
    env = stubbed_env(
        tmp_path,
        dict.fromkeys(("apt-get", "pip", "uv", "python"), logging),
        PIP_NO_PROXY="",
        PIP_INDEX_URL="",
        PIP_EXTRA_INDEX_URL="",
    )
    rewritten = _sandboxed(
        body,
        {
            "/opt/osprey-engine-packages": ctx,
            "/opt/osprey": opt,
            "/tmp/engine-install": tmp_path / "work",
        },
    )
    result = run_body(rewritten, env)
    assert result.returncode == 0, result.stderr
    assert not log.exists(), f"the install layer ran tools with nothing staged: {log.read_text()}"
    assert not any(opt.iterdir()), "an image record was written with nothing declared"


def test_the_builder_exempts_the_carried_pins_from_the_cutoff(text, tmp_path, uv, index):
    """A build environment starts empty, so the builder's flags must let it take
    a carried release newer than the cutoff while every other build requirement
    stays held to it. The builder's own uv flags drive a real resolve of a build
    environment needing the carried distribution and an unpinned one."""
    fresh = tmp_path / "build-env"
    base_env = {**os.environ, "UV_NO_CONFIG": "1", "UV_CACHE_DIR": str(tmp_path / "uv-cache")}
    subprocess.run(
        [uv, "venv", "-q", "--python", sys.executable, str(fresh)], check=True, env=base_env
    )
    resolving = (
        "#!/bin/sh\n"
        '[ "$1" = build ] || exit 1\n'
        "shift\n"
        'args=""\n'
        "while [ $# -gt 1 ]; do\n"
        '  case "$1" in\n'
        "    --wheel) shift ;;\n"
        "    --python|--out-dir) shift 2 ;;\n"
        '    --build-constraints) args="$args -c $2"; shift 2 ;;\n'
        '    *) args="$args $1"; shift ;;\n'
        "  esac\n"
        "done\n"
        f"exec {shlex.quote(uv)} pip install --python {shlex.quote(str(fresh / 'bin' / 'python'))} "
        f"--default-index {index.url} $args carried young\n"
    )
    staged = [
        {
            "form": "path",
            "spec": "engines/my_engine",
            "name": "my-engine",
            "version": "1.0",
            "src": "src/0-my_engine",
            "system": {"build": [], "run": []},
        },
    ]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UV_NO_CONFIG", "1")
        patch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
        result, _, _ = _builder(
            text, tmp_path, staged=staged, carried="carried==1.0\n", uv=resolving
        )
    assert result.returncode == 0, result.stdout + result.stderr
    assert _installed(fresh / "bin" / "python") == {"carried": "1.0", "young": "1.0"}


#: An in-tree build backend that records, into the wheel's directory, the
#: versions of `carried` and `young` its build environment took and the
#: version it was handed, then writes a minimal wheel at that version.
_RECORDING_BACKEND = """
import base64, hashlib, json, os, zipfile
from importlib.metadata import version


def get_requires_for_build_wheel(config_settings=None):
    return []


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    handed = os.environ["SETUPTOOLS_SCM_PRETEND_VERSION"]
    seen = {
        "carried": version("carried"),
        "young": version("young"),
        "generic": handed,
        "named": os.environ.get("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MY_ENGINE"),
    }
    with open(os.path.join(wheel_directory, "build-env.json"), "w") as out:
        json.dump(seen, out)
    info = f"my_engine-{handed}.dist-info"
    files = {
        "my_engine/__init__.py": "",
        f"{info}/METADATA": f"Metadata-Version: 2.1\\nName: my-engine\\nVersion: {handed}\\n",
        f"{info}/WHEEL": "Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\n"
        "Tag: py3-none-any\\n",
    }
    name = f"my_engine-{handed}-py3-none-any.whl"
    record = []
    with zipfile.ZipFile(os.path.join(wheel_directory, name), "w") as archive:
        for file, content in files.items():
            archive.writestr(file, content)
            sha = base64.urlsafe_b64encode(hashlib.sha256(content.encode()).digest())
            record.append(f"{file},sha256={sha.rstrip(b'=').decode()},{len(content)}")
        archive.writestr(f"{info}/RECORD", "\\n".join([*record, f"{info}/RECORD,,"]) + "\\n")
    return name
"""


def _real_uv(uv: str) -> str:
    return f'#!/bin/sh\nexec {shlex.quote(uv)} "$@"\n'


def test_the_real_uv_build_takes_the_carried_release_and_holds_the_rest(text, tmp_path, uv, index):
    """The builder's own `uv build --wheel`, with the recipe's uv, on a path
    package whose build requires the carried distribution (released after the
    cutoff) and an unpinned one with releases on both sides of it: the build
    environment takes carried 1.0 and young 1.0, and the backend is handed the
    host-resolved version under both pretend variables."""
    staged = [
        {
            "form": "path",
            "spec": "engines/my_engine",
            "name": "my-engine",
            "version": "1.2.3",
            "src": "src/0-my_engine",
            "system": {"build": [], "run": []},
        },
    ]
    source = {
        "pyproject.toml": "[build-system]\n"
        'requires = ["carried", "young"]\n'
        'build-backend = "recording_backend"\n'
        'backend-path = ["."]\n\n'
        '[project]\nname = "my-engine"\ndynamic = ["version"]\n',
        "recording_backend.py": _RECORDING_BACKEND,
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UV_NO_CONFIG", "1")
        patch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
        result, _, out = _builder(
            text,
            tmp_path,
            staged=staged,
            carried="carried==1.0\n",
            uv=_real_uv(uv),
            index_url=index.url,
            source=source,
        )
    assert result.returncode == 0, result.stdout + result.stderr
    seen = json.loads((out / "wheels" / "build-env.json").read_text())
    assert seen == {"carried": "1.0", "young": "1.0", "generic": "1.2.3", "named": "1.2.3"}
    assert (out / "wheels" / "my_engine-1.2.3-py3-none-any.whl").is_file()


def _reaches_pypi() -> bool:
    import urllib.request

    try:
        urllib.request.urlopen("https://pypi.org/simple/hatch-vcs/", timeout=5).close()
    except OSError:
        return False
    return True


def test_a_hatch_vcs_path_package_builds_at_the_host_resolved_version(text, tmp_path, uv):
    """hatch-vcs asks setuptools-scm for a version without naming the
    distribution, so only the generic pretend variable reaches it; with no VCS
    metadata in the build context, the real hatchling + hatch-vcs build must
    still come out at the version resolved on the host."""
    if not _reaches_pypi():
        pytest.skip("PyPI is not reachable for hatchling and hatch-vcs")
    staged = [
        {
            "form": "path",
            "spec": "engines/my_hv",
            "name": "my-hv",
            "version": "1.2.3",
            "src": "src/0-my_engine",
            "system": {"build": [], "run": []},
        },
    ]
    source = {
        "pyproject.toml": "[build-system]\n"
        'requires = ["hatchling", "hatch-vcs"]\n'
        'build-backend = "hatchling.build"\n\n'
        '[project]\nname = "my-hv"\ndynamic = ["version"]\n\n'
        '[tool.hatch.version]\nsource = "vcs"\n\n'
        '[tool.hatch.build.targets.wheel]\npackages = ["my_hv.py"]\n',
        "my_hv.py": "",
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UV_NO_CONFIG", "1")
        patch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
        result, _, out = _builder(
            text, tmp_path, staged=staged, carried="", uv=_real_uv(uv), source=source
        )
    assert result.returncode == 0, result.stdout + result.stderr
    built = sorted(p.name for p in (out / "wheels").glob("*.whl"))
    assert built == ["my_hv-1.2.3-py2.py3-none-any.whl"], built


# ── Font cache ───────────────────────────────────────────────────────────────
#
# matplotlib builds its font cache on first import, which takes seconds. The
# runtime stage ends by importing font_manager once, so the cache is part of
# every image built on it and no container pays that build at run time.

#: The step that builds matplotlib's font cache into the image.
FONT_CACHE_IMPORT = 'python -c "import matplotlib.font_manager"'


def test_the_runtime_stage_ends_by_building_the_font_cache(text: str) -> None:
    """The last RUN of the runtime stage is the bare font_manager import: no
    condition guards it, so a framework that cannot import matplotlib fails the
    build, and the final image builds on that stage."""
    stages = _stages(text)
    runs = _run_bodies_of(stages[RUNTIME_STAGE])
    assert any(FONT_CACHE_IMPORT in body for body in runs), (
        "the runtime stage never builds matplotlib's font cache"
    )
    assert runs[-1].strip() == FONT_CACHE_IMPORT, (
        "the font cache step must be the runtime stage's last RUN, with nothing around it"
    )
    assert stages[""].startswith(f"FROM {RUNTIME_STAGE}\n"), (
        "the final image does not derive from the runtime stage"
    )


def test_the_runtime_stage_ends_by_building__mutation_drops_the_step(text: str) -> None:
    mutated = text.replace(f"RUN {FONT_CACHE_IMPORT}\n", "", 1)
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="never builds"):
        test_the_runtime_stage_ends_by_building_the_font_cache(mutated)


def test_the_runtime_stage_ends_by_building__mutation_guards_the_step(text: str) -> None:
    mutated = text.replace(
        f"RUN {FONT_CACHE_IMPORT}\n",
        f'RUN if [ -n "$MPL" ]; then {FONT_CACHE_IMPORT}; fi\n',
        1,
    )
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="with nothing around it"):
        test_the_runtime_stage_ends_by_building_the_font_cache(mutated)


def test_the_runtime_stage_ends_by_building__mutation_final_from_va_base(text: str) -> None:
    final = text.rindex(f"\nFROM {RUNTIME_STAGE}\n")
    mutated = text[:final] + text[final:].replace(
        f"\nFROM {RUNTIME_STAGE}\n", "\nFROM va-base\n", 1
    )
    assert mutated != text, "mutation is stale"
    with pytest.raises(AssertionError, match="does not derive"):
        test_the_runtime_stage_ends_by_building_the_font_cache(mutated)
