"""Every image that installs the framework with pip installs its workspace members locally.

pip cannot see a uv workspace. The framework requires each member listed in
:data:`osprey.deployment.members.WORKSPACE_MEMBERS`, so an image recipe that
installs the framework from a checkout (or a dev-staged wheel) without also
handing pip the matching member would resolve that member from PyPI: a released
snapshot beside checkout framework code, or no match at all for a member that
has never been published.

Two recipe shapes carry this obligation, and both are executed here under a
real ``sh`` with a recording ``pip`` stub rather than grepped, so the tests pin
what pip is actually asked to do:

- the standalone Virtual Accelerator image (``docker/virtual-accelerator/
  Containerfile``) carries exactly the ``WORKSPACE_MEMBERS`` -- a stage of its
  own reads them from ``osprey.deployment.members`` and selects them out of the
  context's ``packages/``, so a member the framework does not ship with
  (``NOT_SHIPPED``: the panels, the engine) never reaches the image -- and
  builds each from source before the framework, under its own stream's
  ``SETUPTOOLS_SCM_PRETEND_VERSION`` (osprey-connectors' and osprey-facility's
  own numbers, everything else the framework's);
- the service Dockerfiles whose dev wheel layer resolves the framework wheel
  with an extra pass every staged non-framework wheel in that same pip call.
"""

from __future__ import annotations

import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys

import pytest

import osprey
from osprey.deployment.members import NOT_SHIPPED, WORKSPACE_MEMBERS
from tests.deployment._proxy_idiom import run_instructions

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CONTAINERFILE = REPO_ROOT / "docker" / "virtual-accelerator" / "Containerfile"
MEMBERS_MODULE = REPO_ROOT / "src" / "osprey" / "deployment" / "members.py"
#: The engine package: a workspace member the framework does not ship with.
ENGINE = "osprey-pyorbit"
SERVICES_DIR = pathlib.Path(osprey.__file__).parent / "templates" / "services"

# Service recipes whose wheel layer resolves the dev framework wheel with an
# extra, mapped to that extra.
RESOLVING_SERVICES = {
    "virtual_accelerator": "virtual-accelerator",
    "gchat_bridge": "gchat",
    "teams_bridge": "teams",
}

OSPREY_VERSION = "2026.9.23.dev7"
OSPREY_CONNECTORS_VERSION = "2026.10.0.post3+g123456789"
OSPREY_FACILITY_VERSION = "2026.11.2.post1+g987654321"
#: The members on their own calendar stream, each with the build arg carrying its number.
OWN_STREAM_VERSIONS = {
    "osprey-connectors": ("OSPREY_CONNECTORS_VERSION", OSPREY_CONNECTORS_VERSION),
    "osprey-facility": ("OSPREY_FACILITY_VERSION", OSPREY_FACILITY_VERSION),
}


def _run_bodies(text: str) -> list[str]:
    """Every RUN instruction's shell body, as the shell receives it."""
    return [instruction.removeprefix("RUN ") for instruction in run_instructions(text)]


def _record_pip(tmp_path: pathlib.Path) -> tuple[dict[str, str], pathlib.Path]:
    """An env whose ``pip`` appends ``<SCM version>\\t<argv>`` per call and exits 0.

    Its ``python`` exits 0 too: each install ends in ``python -m
    osprey.deployment.pyaml_owner``, which would otherwise run against this
    host's environment rather than the recipe's. That every image calls the
    check, and what it decides, is ``tests/deployment/test_pyaml_one_owner.py``'s.
    """
    log = tmp_path / "pip-calls.log"
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    stub = stub_bin / "pip"
    stub.write_text(
        "#!/bin/sh\n"
        'printf "%s\\t%s\\n" "${SETUPTOOLS_SCM_PRETEND_VERSION:-}" "$*"'
        f" >> {shlex.quote(str(log))}\n"
        "exit 0\n"
    )
    stub.chmod(0o755)
    python = stub_bin / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    env = dict(os.environ, PATH=f"{stub_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    env.pop("SETUPTOOLS_SCM_PRETEND_VERSION", None)
    return env, log


def _calls(log: pathlib.Path) -> list[tuple[str, list[str]]]:
    out = []
    for line in log.read_text().splitlines():
        version, _, argv = line.partition("\t")
        out.append((version, shlex.split(argv)))
    return out


# ── docker/virtual-accelerator/Containerfile ────────────────────────────────


def _containerfile_install_body() -> str:
    bodies = [b for b in _run_bodies(CONTAINERFILE.read_text()) if "[virtual-accelerator]" in b]
    assert len(bodies) == 1, f"expected one framework-install RUN, got {len(bodies)}"
    return bodies[0]


def _run_containerfile_install(
    tmp_path: pathlib.Path,
    members: tuple[str, ...],
    *,
    failing: str | None = None,
    unset: str | None = None,
) -> tuple[subprocess.CompletedProcess, list[tuple[str, list[str]]]]:
    """Execute the install RUN in a staged tree holding *members* under packages/.

    *unset* names a build arg left at its empty default.
    """
    workdir = tmp_path / "opt-osprey"
    for member in members:
        (workdir / "packages" / member).mkdir(parents=True)
    env, log = _record_pip(tmp_path)
    if failing is not None:
        # A member whose build fails must stop the layer, not be skipped.
        stub = tmp_path / "bin" / "pip"
        stub.write_text(
            stub.read_text().replace(
                "exit 0\n", f'case "$*" in *{failing}*) exit 1;; esac\nexit 0\n'
            )
        )
    env["OSPREY_VERSION"] = OSPREY_VERSION
    for arg, value in OWN_STREAM_VERSIONS.values():
        # A Containerfile ARG with an empty default reaches RUN as an empty variable.
        env[arg] = "" if arg == unset else value
    result = subprocess.run(
        ["sh", "-c", _containerfile_install_body()],
        cwd=workdir,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    return result, (_calls(log) if log.exists() else [])


def test_containerfile_loops_over_every_packages_member():
    """The install layer iterates ``./packages/*/`` rather than naming a member:
    what lands there is the shipped-members stage's selection, so the set is
    ``WORKSPACE_MEMBERS``' alone."""
    body = _containerfile_install_body()
    assert re.search(r"for \w+ in \./packages/\*/;", body), body
    for member in WORKSPACE_MEMBERS:
        assert f"./packages/{member}" not in body, (
            f"the install layer names {member} explicitly instead of looping over packages/*/"
        )


def test_containerfile_installs_each_member_before_the_framework(tmp_path):
    result, calls = _run_containerfile_install(tmp_path, WORKSPACE_MEMBERS)
    assert result.returncode == 0, result.stderr

    member_calls = {
        member: i
        for i, (_, argv) in enumerate(calls)
        for member in WORKSPACE_MEMBERS
        if any(a.rstrip("/").endswith(f"packages/{member}") for a in argv)
    }
    assert set(member_calls) == set(WORKSPACE_MEMBERS), calls
    framework = [i for i, (_, argv) in enumerate(calls) if ".[virtual-accelerator]" in argv]
    assert len(framework) == 1, calls
    assert max(member_calls.values()) < framework[0], (
        f"a member installs after the framework, so pip resolves it from PyPI first: {calls}"
    )


def _pretend_versions(calls: list[tuple[str, list[str]]]) -> dict[str, str]:
    """``{member or "framework": SETUPTOOLS_SCM_PRETEND_VERSION}`` per source build."""
    versions = {}
    for version, argv in calls:
        if ".[virtual-accelerator]" in argv:
            versions["framework"] = version
        for member in WORKSPACE_MEMBERS:
            if any(a.rstrip("/").endswith(f"packages/{member}") for a in argv):
                versions[member] = version
    return versions


def test_containerfile_member_builds_carry_the_pretend_version(tmp_path):
    """The staged context has no .git, so every source build — members and
    framework alike — needs the host-resolved version handed to setuptools-scm.
    osprey-connectors and osprey-facility each have their own calendar stream,
    so each gets its own number; every other build gets the framework's."""
    _, calls = _run_containerfile_install(tmp_path, WORKSPACE_MEMBERS)
    versions = _pretend_versions(calls)
    assert set(versions) == {*WORKSPACE_MEMBERS, "framework"}, calls
    for build, version in versions.items():
        expected = OWN_STREAM_VERSIONS.get(build, (None, OSPREY_VERSION))[1]
        assert version == expected, f"{build} built with {version!r}, not {expected!r}"


@pytest.mark.parametrize("member", sorted(OWN_STREAM_VERSIONS))
def test_containerfile_refuses_an_own_stream_member_without_its_version(tmp_path, member):
    """The framework's number sits outside the framework's floor on an
    own-stream member, so a build missing that member's arg stops before any
    pip call rather than failing later at ``pip check``."""
    arg = OWN_STREAM_VERSIONS[member][0]
    result, calls = _run_containerfile_install(tmp_path, WORKSPACE_MEMBERS, unset=arg)
    assert result.returncode != 0
    assert f"packages/{member}/" in result.stderr, result.stderr
    built = _pretend_versions(calls)
    assert member not in built and "framework" not in built, calls


@pytest.mark.parametrize("arg", sorted(arg for arg, _ in OWN_STREAM_VERSIONS.values()))
def test_containerfile_declares_each_own_stream_version_arg(arg):
    assert re.search(rf"^ARG {arg}=$", CONTAINERFILE.read_text(), re.M)


def test_containerfile_member_failure_fails_the_layer(tmp_path):
    """A failed member build must not be masked by a later loop iteration."""
    first = sorted(WORKSPACE_MEMBERS)[0]
    result, calls = _run_containerfile_install(tmp_path, WORKSPACE_MEMBERS, failing=first)
    assert result.returncode != 0, f"layer succeeded though {first} failed: {calls}"
    assert not any(".[virtual-accelerator]" in argv for _, argv in calls), (
        "the framework installed after a member build failed"
    )


# ── docker/virtual-accelerator/Containerfile: the shipped-members stage ─────
#
# The context carries packages/ whole, so the image's member set is decided by
# one stage that reads WORKSPACE_MEMBERS and copies those directories alone.
# Its RUN executes here under a real sh with this interpreter as `python`.


def _selection_body() -> str:
    bodies = [b for b in _run_bodies(CONTAINERFILE.read_text()) if "WORKSPACE_MEMBERS" in b]
    assert len(bodies) == 1, f"expected one member-selection RUN, got {len(bodies)}"
    return bodies[0]


def _run_member_selection(
    tmp_path: pathlib.Path, present: tuple[str, ...], *, members_module: str | None = None
) -> tuple[subprocess.CompletedProcess, set[str]]:
    """Execute the selection RUN in a context holding *present* under packages/.

    *members_module* replaces the source of ``osprey/deployment/members.py``.
    Returns the result and the member directories the stage selected.
    """
    workdir = tmp_path / "select"
    module = workdir / "src" / "osprey" / "deployment" / "members.py"
    module.parent.mkdir(parents=True)
    module.write_text(members_module or MEMBERS_MODULE.read_text())
    for member in present:
        (workdir / "packages" / member).mkdir(parents=True)
        (workdir / "packages" / member / "pyproject.toml").write_text(
            f'[project]\nname = "{member}"\n'
        )
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    (stub_bin / "python").symlink_to(sys.executable)
    env = dict(os.environ, PATH=f"{stub_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    result = subprocess.run(
        ["sh", "-c", _selection_body()],
        cwd=workdir,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    shipped = workdir / "shipped"
    selected = {p.name for p in shipped.iterdir()} if shipped.is_dir() else set()
    return result, selected


def test_the_image_carries_exactly_the_shipped_members(tmp_path):
    """Every member under packages/ -- the shipped ones, the unshipped ones and
    one in no list at all -- yields exactly WORKSPACE_MEMBERS, with their files."""
    present = (*WORKSPACE_MEMBERS, *NOT_SHIPPED, "zz-new-member")
    result, selected = _run_member_selection(tmp_path, present)
    assert result.returncode == 0, result.stderr
    assert selected == set(WORKSPACE_MEMBERS)
    for member in WORKSPACE_MEMBERS:
        assert (tmp_path / "select" / "shipped" / member / "pyproject.toml").is_file()


def test_the_engine_package_never_reaches_the_image(tmp_path):
    assert ENGINE in NOT_SHIPPED
    _, selected = _run_member_selection(tmp_path, (*WORKSPACE_MEMBERS, *NOT_SHIPPED))
    assert ENGINE not in selected
    final = _stages(CONTAINERFILE.read_text())[""]
    member_copies = [args for kw, args in final if kw == "COPY" and "packages" in args]
    assert member_copies == ["--from=shipped-members /select/shipped/ /opt/osprey/packages/"], (
        "the image's packages/ must come from the selection alone, never the context's "
        f"packages/, which holds the unshipped members: {member_copies}"
    )


def test_the_selection_derives_the_set_rather_than_naming_it(tmp_path):
    """The stage reads osprey.deployment.members: a different list there is a
    different selection, and no member is named in the Containerfile's RUN."""
    body = _selection_body()
    for member in (*WORKSPACE_MEMBERS, *NOT_SHIPPED):
        assert member not in body, f"the selection names {member} instead of deriving it"
    module = 'WORKSPACE_MEMBERS = ("pyaml-cs-osprey", "zz-new-member")\n'
    result, selected = _run_member_selection(
        tmp_path, (*WORKSPACE_MEMBERS, *NOT_SHIPPED, "zz-new-member"), members_module=module
    )
    assert result.returncode == 0, result.stderr
    assert selected == {"pyaml-cs-osprey", "zz-new-member"}


def test_a_shipped_member_missing_from_the_context_fails_by_name(tmp_path):
    missing = sorted(WORKSPACE_MEMBERS)[-1]
    present = tuple(m for m in WORKSPACE_MEMBERS if m != missing)
    result, _ = _run_member_selection(tmp_path, present)
    assert result.returncode != 0
    assert f"packages/{missing}" in result.stderr, result.stderr


def test_an_unreadable_member_list_fails_the_stage(tmp_path):
    result, selected = _run_member_selection(
        tmp_path, WORKSPACE_MEMBERS, members_module="WORKSPACE_MEMBERS = ()\n"
    )
    assert result.returncode != 0
    assert not selected


# ── docker/virtual-accelerator/Containerfile: the dependency layer ──────────
#
# The third-party closure installs from a requirements file the
# `dependency-set` stage exports from uv.lock, in a layer keyed on that file
# alone, so a source change leaves it cached and the image runs the versions CI
# tests. These pin the parts of that: the stage reads only the lock and the
# root manifest with a pinned uv, the export is the framework's closure (the
# shipped members' requirements and no unshipped member's), the layer installs nothing but the export and
# comes before any source, nothing installed afterwards resolves on top of it,
# and the export really is the lock's third-party closure.


def _stages(text: str) -> dict[str, list[tuple[str, str]]]:
    """``{stage name: [(KEYWORD, args), ...]}``; the unnamed final stage is ``""``."""
    stages: dict[str, list[tuple[str, str]]] = {}
    current: list[tuple[str, str]] | None = None
    pending = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending += line[:-1] + " "
            continue
        keyword, _, args = (pending + line).partition(" ")
        pending = ""
        if keyword.upper() == "FROM":
            name = re.search(r"\sAS\s+(\S+)\s*$", args, re.I)
            current = stages.setdefault(name.group(1) if name else "", [])
        assert current is not None, f"instruction before the first FROM: {line}"
        current.append((keyword.upper(), args.strip()))
    return stages


def _dependency_set_body() -> str:
    bodies = [b for b in _run_bodies(CONTAINERFILE.read_text()) if "uv export" in b]
    assert len(bodies) == 1, f"expected one dependency-set RUN, got {len(bodies)}"
    return bodies[0]


def test_dependency_set_stage_reads_only_the_lock_and_root_manifest():
    """Anything else COPYed into that stage would key the dependency layer on it,
    and an unpinned uv could change what the export emits from the same lock."""
    stage = _stages(CONTAINERFILE.read_text())["dependency-set"]
    image = stage[0][1].split()[-3]
    assert re.fullmatch(r"ghcr\.io/astral-sh/uv:\d+\.\d+\.\d+-\S+", image), image
    copies = [args for kw, args in stage if kw == "COPY"]
    assert copies == ["pyproject.toml uv.lock /spec/"], copies


def test_dependency_set_exports_the_lock_as_committed():
    """--frozen: the lock is read, never re-resolved, so a lock out of step with
    a manifest fails the build. --no-emit-workspace: the workspace's own
    distributions build from source, and pip would fetch them from PyPI here.
    No --all-packages and no --package: the export is the framework's closure,
    which takes in the members it ships with and leaves the unshipped ones' out."""
    argv = shlex.split(_dependency_set_body().partition("&&")[0])
    for flag in ("--frozen", "--no-dev", "--no-emit-workspace"):
        assert flag in argv, f"the export lost {flag}: {argv}"
    for flag in ("--all-packages", "--package"):
        assert flag not in argv, f"the export takes {flag}, which reaches unshipped members"
    assert argv[argv.index("--extra") + 1] == "virtual-accelerator", argv
    assert "--no-hashes" not in argv, "the install runs with --require-hashes"
    assert "test -s /spec/requirements.txt" in _dependency_set_body()


def test_dependency_layer_installs_only_the_export_before_any_source():
    """The closure installs from the export alone -- no hand pin beside it to
    drift from the lock -- before src/ or packages/ land, so a source change
    cannot invalidate it."""
    final = _stages(CONTAINERFILE.read_text())[""]
    install = next(
        i for i, (kw, args) in enumerate(final) if kw == "RUN" and "-r /opt/osprey-deps/" in args
    )
    before = [args for kw, args in final[:install] if kw == "COPY"]
    assert before == [
        "--from=dependency-set /spec/requirements.txt /opt/osprey-deps/requirements.txt"
    ], before
    assert shlex.split(final[install][1]) == [
        "pip",
        "install",
        "--no-cache-dir",
        "--require-hashes",
        "--only-binary",
        "pcaspy",
        "-r",
        "/opt/osprey-deps/requirements.txt",
    ], final[install][1]
    sources = [i for i, (kw, args) in enumerate(final) if kw == "COPY" and "src/" in args]
    assert sources and min(sources) > install


def test_source_builds_resolve_nothing_on_top_of_the_lock(tmp_path):
    """Every member and framework build is --no-deps, so pip cannot upgrade a
    locked dependency past the lock's version, and `pip check` follows them so a
    requirement the export does not satisfy fails the build."""
    result, calls = _run_containerfile_install(tmp_path, WORKSPACE_MEMBERS)
    assert result.returncode == 0, result.stderr
    installs = [argv for _, argv in calls if argv[:1] == ["install"]]
    assert len(installs) == len(WORKSPACE_MEMBERS) + 1, calls
    assert all("--no-deps" in argv for argv in installs), installs
    assert [argv for _, argv in calls][-1] == ["check"], calls


def _staged_lock(tmp_path: pathlib.Path) -> pathlib.Path:
    """What the dependency-set stage COPYs in: the root manifest and the lock
    (and nothing else, which the export must not need)."""
    root = tmp_path / "spec"
    root.mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        (root / name).write_bytes((REPO_ROOT / name).read_bytes())
    return root


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not on PATH")
def test_dependency_set_is_the_locks_third_party_closure(tmp_path):
    """Run the stage's real command against the repo's lock: every entry is
    pinned to the lock's version and hashed, the PyAT and pcaspy pins the image
    serves from are the lock's, and no workspace distribution appears.

    This runs whichever uv is on PATH, not the image's pinned one; the two agree
    on the lock's revision or the image build fails at --frozen."""
    import tomllib

    root = _staged_lock(tmp_path)
    body = _dependency_set_body().replace("/spec/", "")
    env = dict(os.environ, UV_CACHE_DIR=str(tmp_path / "uv-cache"))
    result = subprocess.run(
        ["sh", "-c", body],
        cwd=root,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    text = (root / "requirements.txt").read_text()
    pins = {
        (_canonical(name), version)
        for name, version in re.findall(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+)", text, re.M)
    }
    assert pins, text[:500]

    # A name can be locked at more than one version (one per resolution fork),
    # so the comparison is over (name, version) pairs. The workspace's own
    # projects carry no version in the lock (it comes from git at build time).
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    locked = {
        (_canonical(pkg["name"]), pkg["version"]) for pkg in lock["package"] if "version" in pkg
    }
    assert pins <= locked, f"pinned off the lock: {sorted(pins - locked)}"
    assert not {name for name, _ in pins} & {"osprey-framework", *WORKSPACE_MEMBERS, *NOT_SHIPPED}
    assert ENGINE not in text
    for name in ("accelerator-toolbox", "pcaspy"):
        assert {v for n, v in pins if n == name} == {v for n, v in locked if n == name}, name
    entries = re.split(r"^(?=[A-Za-z0-9])", text, flags=re.M)[1:]
    unhashed = [e.split()[0] for e in entries if "--hash=sha256:" not in e]
    assert not unhashed, f"entries without a hash fail --require-hashes: {unhashed}"


# ── service Dockerfile wheel layers ─────────────────────────────────────────


def _wheel_body(service: str) -> str:
    text = (SERVICES_DIR / service / "Dockerfile").read_text()
    bodies = [b for b in _run_bodies(text) if "/tmp/ctx/*.whl" in b]
    assert len(bodies) == 1, f"{service}: expected exactly one wheel RUN, got {len(bodies)}"
    return bodies[0]


def _wheel_name(dist: str) -> str:
    return f"{dist.replace('-', '_')}-2026.9.23-py3-none-any.whl"


def _run_wheel_layer(service: str, tmp_path: pathlib.Path, staged: list[str]) -> list[list[str]]:
    ctx = tmp_path / "ctx"
    ctx.mkdir()
    (ctx / ".osprey-layer-anchor").write_text("")
    for dist in staged:
        (ctx / _wheel_name(dist)).write_text("")
    env, log = _record_pip(tmp_path)
    result = subprocess.run(
        ["sh", "-c", _wheel_body(service).replace("/tmp/ctx", str(ctx))],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert result.returncode == 0, f"{service}: wheel RUN failed:\n{result.stderr}"
    return [argv for _, argv in _calls(log)]


def _resolving_call(service: str, calls: list[list[str]]) -> list[str]:
    extra = RESOLVING_SERVICES[service]
    resolving = [c for c in calls if any(a.endswith(f".whl[{extra}]") for a in c)]
    assert len(resolving) == 1, f"{service}: expected one resolving call, got {calls}"
    return resolving[0]


@pytest.mark.parametrize("service", sorted(RESOLVING_SERVICES))
def test_resolving_call_names_every_member_wheel_glob(service):
    """The resolving call takes every staged non-framework wheel, not one by name."""
    body = _wheel_body(service)
    assert "$(ls /tmp/ctx/*.whl | grep -v /osprey_framework-)" in body, body
    assert "osprey_connectors-*.whl" not in body, (
        f"{service}: the resolving call still names the connectors wheel alone"
    )


@pytest.mark.parametrize("service", sorted(RESOLVING_SERVICES))
def test_resolving_call_passes_every_staged_member_wheel(service, tmp_path):
    calls = _run_wheel_layer(service, tmp_path, ["osprey-framework", *WORKSPACE_MEMBERS])
    resolving = _resolving_call(service, calls)
    names = [pathlib.Path(a.split("[")[0]).name for a in resolving if ".whl" in a]
    for member in WORKSPACE_MEMBERS:
        assert _wheel_name(member) in names, (
            f"{service}: {member} wheel missing from the resolving call, so pip "
            f"would fetch it from PyPI: {resolving}"
        )
    assert names.count(_wheel_name("osprey-framework")) == 1, (
        f"{service}: the framework wheel appears other than once (with its extra): {resolving}"
    )


@pytest.mark.parametrize("service", sorted(RESOLVING_SERVICES))
def test_resolving_call_with_only_the_framework_wheel(service, tmp_path):
    """No member wheel staged: the call still runs, carrying just the framework."""
    calls = _run_wheel_layer(service, tmp_path, ["osprey-framework"])
    resolving = _resolving_call(service, calls)
    assert [a for a in resolving if ".whl" in a] == [
        a for a in resolving if a.endswith(f".whl[{RESOLVING_SERVICES[service]}]")
    ], resolving
