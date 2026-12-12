"""E2E: the container privilege split, over both shipped topologies.

Every assertion here is made against a **real image built from a real
``osprey build`` render**, because the split is a filesystem fact and nothing
short of the built image can report it. A unit test can prove the Dockerfile
template emits a ``chown`` line; only ``stat`` inside the container proves the
line landed on the file it names, in the layer order that makes it stick.

Two renders of the ``demo`` preset are built (one ``osprey init``
+ ``osprey build``, which renders the deployment's own project AND one per
layer):

* the **base render** — the single-user, restricted tier. Its permission render
  denies ``setup_patch``, and its ``build/config.yml`` is root-owned.
* the **admin render** (``<repo>-admin``) — the one tier that lifts the floor.
  Its ``build/config.yml`` is root-owned too: no image hands the file that says
  what the agent may do to the agent's user, whatever its tier, and the setup
  tool refuses inside a container.

What each group pins:

``TestReadOnlyRenderZone`` — the render zone is the agent's ceiling. The
config the agent runs under is root-owned and unwritable by ``osprey``; the
state zone (``var/spool``) it must write is writable; the server the image
actually starts runs as uid 1000; and the entrypoint demonstrably ran and
dropped privileges before it did.

``TestAdminTierConfigWrites`` — the admin tier across the split: its image
keeps ``config.yml`` root-owned, the agent's user cannot rewrite it (through
the framework's own writer, not only ``touch``), no browser route writes it
(``PATCH /api/config`` answers ``404``), and a container restart is what
re-renders ``.claude/settings.json`` from a change made to it — as root, in the
entrypoint, into a tree the serving process cannot write.

``TestMultiUserSeeding`` — the per-user seeding target and its owners: skills
land in the render zone at ``<container_project_dir>/build/.claude/skills``
(the only scope the launcher's ``--setting-sources project`` actually loads),
root-owned so a session cannot edit the skills the next session reads, while
the claude-config volume is handed to the runtime uid.

``TestControlIdentity`` — a card's control identity. A container started with
``OSPREY_CONTROL_IDENTITY=alice`` and the rewrite script's staged directory
bound read-only resolves uid 1000 to ``alice`` while every file stays owned by number and
``osprey`` still names uid 1000; both ``gosu`` spellings keep the mounts'
groups; a restart leaves one identity line; ``BASE_IMAGE_ACCOUNTS`` lists the
image's accounts. The wire proof runs ``_ca_client_name_sniffer.py`` in the
container: a CA client's CLIENT_NAME message says ``alice`` (``osprey`` in a
plain container), and a PVA put's ``op.account()`` says ``alice``.

Cost discipline: TWO images, built from one shared ``osprey init`` + ``osprey
build``, as module-scoped fixtures. Everything above the deployment ``COPY``
is byte-identical between the two renders, so the second build reuses the
first's layer cache and costs a ``COPY`` plus two ``RUN``s.

The images are built for the HOST platform, unlike ``test_dockerfile_e2e.py``
which pins linux/amd64 on arm64 hosts. That pin is for a dependency-wheel
availability problem; these tests assert file ownership and uids, which are
architecture-independent, and a native build is what ``osprey up`` produces on
the same host — emulating a second architecture would only add a cold layer
cache to a suite that already builds two images.

Skipped entirely when docker is unavailable.
"""

from __future__ import annotations

import contextlib
import copy
import http.cookiejar
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.main import cli
from osprey.deployment.compose_generator import resolve_project_name
from osprey.deployment.web_terminals.naming import web_container_name
from osprey.deployment.web_terminals.render_images import DEPLOYMENT_IMAGE_ARG
from osprey.deployment.web_terminals.seeding import seed_user_containers
from osprey.deployment.wheel_build import _copy_local_framework_for_override
from osprey.port_layout import default_port
from osprey.utils.workspace import container_image_context
from tests._container_support import docker_cli_unavailable_reason_once
from tests.e2e._image_record import record_credential_mounts

_DOCKER_UNAVAILABLE = docker_cli_unavailable_reason_once()


#: The port the project image serves on INSIDE the container: the ``web`` slot
#: of the layout, which ``Dockerfile.j2`` renders into its ``EXPOSE`` line. The
#: image is built from a config that never moves ``deployment.port_base``, so
#: the layout's default base is the right one to derive it at.
_WEB_SLOT = default_port("web")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.dockerbuild,
    pytest.mark.skipif(_DOCKER_UNAVAILABLE is not None, reason=_DOCKER_UNAVAILABLE or ""),
]

PRESET = "demo"
REPO_NAME = "psplit"
BUILD_TIMEOUT = 3600  # a cold build compiles the EPICS toolchain from source
RUN_TIMEOUT = 300
HEALTH_TIMEOUT = 420  # osprey web boots the full MCP/ARIEL stack before binding

#: Tag prefix for every image and container this module creates, so a stray
#: left by a killed run is recognizable (and greppable) rather than anonymous.
TAG_PREFIX = "osprey-e2e-privsplit"

#: The claude-config volume mount point, and the env var whose presence IS the
#: mount as far as ``ownership._volume_store`` is concerned.
CLAUDE_CONFIG_DIR = "/data/claude-config"

#: A config key that provably re-renders ``.claude/settings.json``: disabling an
#: agent drops its ``Task(...)`` entry from the rendered permission surface. A
#: key that touches no artifact would leave the restart with nothing to
#: regenerate and the test asserting on a no-op.
DRIFT_KEY = "claude_code.agents.channel-finder.enabled"


# ── docker helpers ───────────────────────────────────────────────────────────


def _docker(*args: str, timeout: int = RUN_TIMEOUT, stdin: bytes | None = None):
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=stdin is None,
        input=stdin,
        timeout=timeout,
    )


def _exec(cid: str, *cmd: str, user: str = "0", env: dict[str, str] | None = None):
    """``docker exec`` as *user* (root by default — the image has no USER)."""
    env_args: list[str] = []
    for key, value in (env or {}).items():
        env_args += ["-e", f"{key}={value}"]
    return _docker("exec", "-u", user, *env_args, cid, *cmd)


def _exec_python(cid: str, script: str, user: str = "0", env: dict[str, str] | None = None):
    """Run *script* through the image's own python, inside the container.

    The framework's modules are the source of truth for the store format and
    the ownership rules, so the probes below drive them rather than
    reimplementing a record layout a refactor could silently move.
    """
    env_args: list[str] = []
    for key, value in (env or {}).items():
        env_args += ["-e", f"{key}={value}"]
    return subprocess.run(
        ["docker", "exec", "-i", "-u", user, *env_args, cid, "python", "-"],
        capture_output=True,
        text=True,
        input=script,
        timeout=RUN_TIMEOUT,
    )


def _logs(cid: str) -> str:
    out = _docker("logs", cid, timeout=30)
    return (out.stdout or "") + (out.stderr or "")


def _is_running(cid: str) -> bool:
    return _docker("inspect", "-f", "{{.State.Running}}", cid, timeout=30).stdout.strip() == "true"


def _host_port(cid: str) -> int:
    out = _docker("port", cid, f"{_WEB_SLOT}/tcp", timeout=30)
    assert out.returncode == 0, f"docker port failed: {out.stderr}"
    return int(out.stdout.strip().splitlines()[0].rsplit(":", 1)[1])


def _wait_for_health(base_url: str, cid: str, timeout: float = HEALTH_TIMEOUT) -> None:
    deadline = time.monotonic() + timeout
    last = "no response"
    while time.monotonic() < deadline:
        if not _is_running(cid):
            pytest.fail(f"container exited before becoming healthy:\n{_logs(cid)[-4000:]}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as resp:
                if resp.status == 200 and json.loads(resp.read()).get("status") == "healthy":
                    return
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = str(exc)
        time.sleep(1.0)
    pytest.fail(f"server never became healthy ({last}):\n{_logs(cid)[-4000:]}")


# The launcher prints its one-time login URL once at startup; the container
# mints its OWN operator secret, so the token exists nowhere but its log.
_OPEN_URL_RE = re.compile(r"Open:\s*(http://\S+\?token=\S+)")


def _login_opener(base_url: str, cid: str) -> urllib.request.OpenerDirector:
    """Exchange the container's printed ``?token=`` URL for a session cookie.

    Mirrors ``test_dockerfile_e2e._login_opener``: every ``/api/*`` route is
    behind the web-auth gate, and a browser gets in by following the announced
    URL, which sets an HttpOnly session cookie.
    """
    match = _OPEN_URL_RE.search(_logs(cid))
    assert match, f"container never printed an 'Open: …?token=…' URL:\n{_logs(cid)[-4000:]}"
    query = urllib.parse.urlparse(match.group(1)).query
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )
    with opener.open(f"{base_url}/?{query}", timeout=15) as resp:
        assert resp.status == 200, f"token exchange returned {resp.status}"
    return opener


def _api_patch(base_url: str, opener, path: str, body: dict, timeout: float = 60):
    """PATCH a JSON body to *path*; return ``(status, body)``.

    The same-origin ``Origin`` header is required, not decorative: ``/api/*``
    mutations are cookie-authenticated, so the gate refuses one without it 403,
    and a 404 is then the app's own answer rather than the gate's.
    """
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Origin": base_url},
        method="PATCH",
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()[:2000]


# ── the shared render + the two images ───────────────────────────────────────


@pytest.fixture(scope="module")
def preset_repo(tmp_path_factory) -> Path:
    """One ``osprey init`` + ``osprey build`` of the preset, shared by both images.

    ``--no-git`` because nothing reads history and the tmp tree may sit inside
    another repository; ``--skip-deps``/``--skip-lifecycle`` because the images
    install their own dependencies and no service is started here. The images
    boot on their own, outside any stack, where a terminal's agent record is
    the host-local one, which keeps the embedded backend: a ClickHouse store
    runs only in a stack.
    """
    repo = tmp_path_factory.mktemp("privilege-split") / REPO_NAME
    runner = CliRunner()
    created = runner.invoke(
        cli,
        [
            "init",
            str(repo),
            "--preset",
            PRESET,
            "--no-git",
            "--set",
            "agent_record.backend=embedded",
        ],
    )
    assert created.exit_code == 0, created.output
    built = runner.invoke(cli, ["build", "--repo", str(repo), "--skip-deps", "--skip-lifecycle"])
    assert built.exit_code == 0, built.output
    return repo


@pytest.fixture(scope="module")
def rendered_config(preset_repo: Path) -> dict:
    return yaml.safe_load((preset_repo / "build" / "config.yml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def admin_project(rendered_config: dict) -> str:
    """The admin render's project name, read from the render's own catalog.

    Derived rather than spelled: the catalog is what ``osprey build`` renders a
    project per, so a hand-written ``<repo>-admin`` here would be a second
    source of truth that a naming change could silently desynchronize.
    """
    catalog = rendered_config["modules"]["web_terminals"]["renders"]
    return catalog["admin"]["project"]


def _build_image(context: Path, tag: str, deployment_image: str | None = None) -> None:
    """Build *context*: a login's image on top of *deployment_image*, or else the
    deployment's own with the local dev wheel staged into it.

    A login's image installs nothing; it is the deployment's image plus its own
    render (#3322). The deployment's wheel is not optional. The Dockerfile's default ``OSPREY_PIP_SPEC`` is
    the PyPI release, and everything under test here — the reserved-path gate,
    the retired config route, the entrypoint itself — is unreleased. Without the staged wheel these tests would build an image
    that does not contain the code they claim to be testing and report green.
    Staged through the production helper (``osprey up --dev``'s own path), so
    the framework AND the connectors workspace member both land.
    """
    if deployment_image:
        build_arg = f"{DEPLOYMENT_IMAGE_ARG}={deployment_image}"
    else:
        staged = _copy_local_framework_for_override(str(context))
        assert staged, f"could not stage the local dev wheel into {context}"
        build_arg = "OSPREY_DEV=1"
    build = subprocess.run(
        [
            "docker",
            "build",
            "-f",
            str(context / "build" / "Dockerfile"),
            "-t",
            tag,
            "--build-arg",
            build_arg,
            "--label",
            f"com.osprey.project={context.name}",
            ".",
        ],
        cwd=context,
        capture_output=True,
        text=True,
        timeout=BUILD_TIMEOUT,
        env={**os.environ, "DOCKER_BUILDKIT": "1"},
    )
    assert build.returncode == 0, (
        f"docker build failed for {tag}:\n--- stdout ---\n{build.stdout[-4000:]}"
        f"\n--- stderr ---\n{build.stderr[-4000:]}"
    )


@pytest.fixture(scope="module")
def ro_image(preset_repo: Path, rendered_config: dict):
    """The base (restricted) render's image. Yields ``(tag, project_name)``."""
    project = rendered_config["project_name"]
    tag = f"{TAG_PREFIX}-ro:{uuid.uuid4().hex[:8]}"
    try:
        _build_image(container_image_context(preset_repo, project), tag)
        yield tag, project
    finally:
        _docker("rmi", "-f", tag, timeout=120)


@pytest.fixture(scope="module")
def admin_image(preset_repo: Path, admin_project: str, ro_image):
    """The admin render's image, built on the base one. Yields ``(tag, project_name)``."""
    tag = f"{TAG_PREFIX}-admin:{uuid.uuid4().hex[:8]}"
    try:
        _build_image(container_image_context(preset_repo, admin_project), tag, ro_image[0])
        yield tag, admin_project
    finally:
        _docker("rmi", "-f", tag, timeout=120)


def _run_web(tag: str, *extra: str) -> str:
    """Start a container on the image's own CMD, port published on loopback.

    The CMD is ``osprey web``, which holds the agent record: *extra* carries the
    record's credentials (:func:`tests.e2e._image_record.record_credential_mounts`),
    supplied at run time like every other secret.
    """
    name = f"{TAG_PREFIX}-{uuid.uuid4().hex[:8]}"
    run = _docker(
        "run",
        "-d",
        "--name",
        name,
        "-p",
        f"127.0.0.1:0:{_WEB_SLOT}",
        *extra,
        tag,
        timeout=120,
    )
    assert run.returncode == 0, f"docker run failed: {run.stderr}"
    return name


# ── the read-only render zone (single-user, restricted tier) ─────────────────


@pytest.fixture(scope="class")
def ro_container(ro_image, preset_repo: Path, tmp_path_factory):
    """The base image, running its real CMD (``osprey web``), healthy.

    The real CMD and not ``sleep infinity``: the uid assertion below is about
    the process that serves requests, and a sleeper would prove the entrypoint
    drops privileges for *something* while saying nothing about the server.

    Class-scoped, not module-scoped, so it is gone before the admin tier's own
    server starts. Each of these containers boots the deployment's full MCP and
    ARIEL stack; two of them alive at once on one machine starve each other,
    and the second one's health wait is where that shows up.
    """
    tag, project = ro_image
    cid = _run_web(
        tag, *record_credential_mounts(preset_repo, project, tmp_path_factory.mktemp("ro-creds"))
    )
    try:
        _wait_for_health(f"http://127.0.0.1:{_host_port(cid)}", cid)
        yield SimpleNamespace(cid=cid, project=project, root=f"/app/{project}")
    finally:
        _docker("rm", "-f", cid, timeout=120)


class TestReadOnlyRenderZone:
    """The restricted tier: the agent cannot rewrite what decides its limits."""

    def test_render_zone_config_is_root_owned(self, ro_container):
        """``config.yml`` is the file that says what the agent may do, and this
        tier's Dockerfile deliberately omits the chown that would hand it over."""
        stat = _exec(ro_container.cid, "stat", "-c", "%U", f"{ro_container.root}/build/config.yml")
        assert stat.returncode == 0, stat.stderr
        assert stat.stdout.strip() == "root"

    def test_agent_user_cannot_write_the_render_zone_config(self, ro_container):
        """Ownership is only the mechanism; refusal is the property. Asked as
        the agent's own user, which is what the running server actually is."""
        touch = _exec(
            ro_container.cid, "gosu", "osprey", "touch", f"{ro_container.root}/build/config.yml"
        )
        assert touch.returncode != 0, "the agent's user could write the render zone's config.yml"
        assert "Permission denied" in touch.stderr

    def test_agent_user_can_write_the_spool_zone(self, ro_container):
        """The other half, and the one a too-broad chown would break: a refusal
        nobody can record is a refusal only the agent's own transcript saw."""
        probe = f"{ro_container.root}/var/spool/e2e-privsplit-probe"
        touch = _exec(ro_container.cid, "gosu", "osprey", "touch", probe)
        assert touch.returncode == 0, (
            f"the agent's user cannot write the spool zone:\n{touch.stderr}"
        )

    def test_the_served_process_runs_as_the_runtime_uid(self, ro_container):
        """``osprey web`` — the image's CMD — runs as uid 1000, not as root.

        The uid is asserted numerically because that is the contract the
        outside world agrees with: ``OSPREY_RUNTIME_UID`` states the pair and
        the host-side volume seeding chowns to what it says.
        """
        ps = _exec(ro_container.cid, "ps", "-o", "uid=,args=", "-e")
        assert ps.returncode == 0, ps.stderr
        served = [line for line in ps.stdout.splitlines() if "osprey web" in line]
        assert served, f"no `osprey web` process in the container:\n{ps.stdout}"
        assert all(line.split()[0] == "1000" for line in served), (
            f"the served process is not the osprey uid:\n{ps.stdout}"
        )

    def test_the_entrypoint_ran_and_dropped_privileges(self, ro_container):
        """There is no ``USER`` line in this image — the drop is the
        entrypoint's doing, and its absence would be silent without this."""
        logs = _logs(ro_container.cid)
        assert "[osprey-entrypoint] starting:" in logs, logs[-4000:]
        assert "dropping privileges to the osprey user" in logs, logs[-4000:]


# ── the admin tier: config writes survive the split ──────────────────────────


#: The port the record listens on inside its container, as compose runs it.
_RECORD_CONTAINER_PORT = 8000


def _admin_render_user(rendered_config: dict, project: str) -> str:
    """The roster user whose tier renders *project*: the terminal the admin image runs."""
    web_terminals = rendered_config["modules"]["web_terminals"]
    for entry in web_terminals["users"]:
        if (
            isinstance(entry, dict)
            and web_terminals["renders"][entry["tier"]]["project"] == project
        ):
            return entry["name"]
    raise AssertionError(f"no roster user runs the {project} render")


@contextlib.contextmanager
def _record_beside(deployment_tag: str, preset_repo: Path) -> Iterator[tuple[str, str]]:
    """An agent-record from the deployment's image on a network of its own.

    A tier image is a terminal of the stack, and a terminal reads the record
    compose runs beside it: this runs that service, with the build's service
    file, and yields the network and the record's URL on it.
    """
    from osprey.agent_record import credentials as creds
    from osprey.agent_record import service as record_service

    token = uuid.uuid4().hex[:8]
    network = f"{TAG_PREFIX}-net-{token}"
    name = f"{TAG_PREFIX}-record-{token}"
    base = "/tmp/agent-record"
    made = _docker("network", "create", network, timeout=60)
    assert made.returncode == 0, made.stderr
    try:
        run = _docker(
            "run",
            "-d",
            "--name",
            name,
            "--network",
            network,
            "--env-file",
            str(preset_repo / creds.SERVICE_FILE),
            "-e",
            f"{record_service.SPOOL_ROOT_ENV}={base}/spool",
            "-e",
            f"{record_service.RECORD_DIR_ENV}={base}/record",
            "-e",
            f"{record_service.ARCHIVE_DIR_ENV}={base}/archive",
            "-e",
            f"{record_service.TRANSCRIPTS_DIR_ENV}={base}/transcripts",
            deployment_tag,
            "sh",
            "-c",
            f"mkdir -p {base}/spool {base}/record {base}/archive {base}/transcripts && "
            "exec osprey agent-record serve --host 0.0.0.0 "
            f"--port {_RECORD_CONTAINER_PORT}",
            timeout=120,
        )
        assert run.returncode == 0, f"docker run failed: {run.stderr}"
        try:
            yield network, f"http://{name}:{_RECORD_CONTAINER_PORT}"
        finally:
            _docker("rm", "-f", name, timeout=120)
    finally:
        _docker("network", "rm", network, timeout=60)


@pytest.fixture(scope="module")
def admin_state(admin_image, ro_image, preset_repo: Path, rendered_config: dict):
    """Drive the admin tier's config lifecycle once, and snapshot it.

    One container, one restart, several assertions — because the restart is the
    expensive step and every assertion below is about a different property of
    the *same* transition. Each test reads one field of the snapshot, so a
    failure still names exactly which property broke.

    The claude-config volume is mounted (and ``CLAUDE_CONFIG_DIR`` set) the way
    the multi-user compose service mounts it.
    """
    from osprey.agent_record import credentials as creds
    from osprey.agent_record import identities as record_ids
    from osprey.agent_record.client import URL_ENV
    from osprey_connectors.identity import AUDIT_IDENTITY_ENV

    tag, project = admin_image
    root = f"/app/{project}"
    render = f"{root}/build"
    settings = f"{render}/.claude/settings.json"
    volume = f"{TAG_PREFIX}-cfg-{uuid.uuid4().hex[:8]}"
    user = _admin_render_user(rendered_config, project)
    record = contextlib.ExitStack()
    network, record_url = record.enter_context(_record_beside(ro_image[0], preset_repo))

    # As compose starts the user's terminal: its own login file, the record's
    # URL and the user's identity. The identity is the audit rung, not
    # OSPREY_TERMINAL_USER: that one also mounts the app under /u/<user>, a
    # prefix only the stack's nginx strips, and this boot is reached directly.
    cid = _run_web(
        tag,
        "--network",
        network,
        "-v",
        f"{volume}:{CLAUDE_CONFIG_DIR}",
        "-e",
        f"CLAUDE_CONFIG_DIR={CLAUDE_CONFIG_DIR}",
        "--env-file",
        str(preset_repo / creds.login_file(record_ids.login_for(user))),
        "-e",
        f"{URL_ENV}={record_url}",
        "-e",
        f"{AUDIT_IDENTITY_ENV}={user}",
    )
    try:
        base_url = f"http://127.0.0.1:{_host_port(cid)}"
        _wait_for_health(base_url, cid)

        before = _exec(cid, "cat", settings)
        assert before.returncode == 0, before.stderr

        opener = _login_opener(base_url, cid)
        status, body = _api_patch(base_url, opener, "/api/config", {"updates": {DRIFT_KEY: False}})

        # The framework's own config writer, as the agent's user: refused,
        # because the image leaves config.yml root-owned for this tier too.
        write_script = (
            "from pathlib import Path\n"
            "from osprey.utils.config_writer import config_update_fields\n"
            f"config_update_fields(Path({root!r}) / 'build' / 'config.yml',"
            f" {{{DRIFT_KEY!r}: False}})\n"
            "print('WROTE')\n"
        )
        agent_write = _exec_python(cid, write_script, user="1000", env={"HOME": "/home/osprey"})

        # The same change made as root, standing in for the deployment's own
        # edit of its render, so the restart-regen assertion below tests the
        # entrypoint and nothing else.
        root_write = _exec_python(cid, write_script, user="0")

        restart = _docker("restart", cid, timeout=180)
        assert restart.returncode == 0, restart.stderr
        # A restart re-publishes the ephemeral port: `-p 127.0.0.1:0:<web slot>` is
        # resolved per start, so the pre-restart URL is refused forever.
        base_url = f"http://127.0.0.1:{_host_port(cid)}"
        _wait_for_health(base_url, cid)

        after = _exec(cid, "cat", settings)
        # The identity directory is globbed rather than named: it is whatever
        # the container's identity resolves to.
        audit_owner = _exec(cid, "sh", "-c", f"stat -c '%U %G %a' {root}/var/spool/*/ | head -1")

        yield SimpleNamespace(
            cid=cid,
            project=project,
            root=root,
            patch_status=status,
            patch_body=body,
            agent_write=agent_write,
            root_write=root_write,
            settings_before=before.stdout,
            settings_after=after.stdout,
            audit_owner=audit_owner,
            logs=_logs(cid),
        )
    finally:
        _docker("rm", "-f", cid, timeout=120)
        _docker("volume", "rm", "-f", volume, timeout=60)
        record.close()


class TestAdminTierConfigWrites:
    """The tier that keeps the setup capability, and what the split leaves it."""

    def test_admin_image_keeps_config_root_owned(self, admin_image):
        """Observed on the file rather than in the template, and paired with the
        refused write, since an owner without a refusal proves only half of it.

        Run through the image's real ENTRYPOINT with no ``--user`` and no
        ``gosu``: the entrypoint has already dropped to ``osprey`` by the time
        the command runs, so this is the agent's own identity trying to write
        the config that says what it may do.
        """
        tag, project = admin_image
        config = f"/app/{project}/build/config.yml"
        run = _docker(
            "run",
            "--rm",
            tag,
            "sh",
            "-c",
            f'echo "USER=$(id -un)"; echo "OWNER=$(stat -c %U {config})"; '
            f"if touch {config}; then echo WROTE; else echo REFUSED; fi",
            timeout=RUN_TIMEOUT,
        )
        assert run.returncode == 0, f"{run.stdout}\n{run.stderr}"
        assert "USER=osprey" in run.stdout, run.stdout
        assert "OWNER=root" in run.stdout, (
            f"the admin render's config.yml is not root-owned:\n{run.stdout}"
        )
        assert "REFUSED" in run.stdout and "WROTE" not in run.stdout, (
            f"the agent's user could write the admin render's config.yml:\n{run.stdout}"
        )

    def test_the_agent_user_cannot_write_its_own_render_config(self, admin_state):
        """Refused through the framework's own writer, not only ``touch``:
        ``config_update_fields`` is how ``setup_patch`` reaches disk on a host."""
        assert admin_state.agent_write.returncode != 0, (
            f"the agent's user rewrote the admin render's config.yml:\n"
            f"{admin_state.agent_write.stdout}\n{admin_state.agent_write.stderr}"
        )
        assert "WROTE" not in admin_state.agent_write.stdout
        assert "Permission denied" in admin_state.agent_write.stderr, admin_state.agent_write.stderr

    def test_the_config_route_is_gone(self, admin_state):
        """No browser writes the configuration: the admin's own authorized
        ``PATCH /api/config`` answers 404, not a gate's 401 or 403."""
        assert admin_state.patch_status == 404, admin_state.patch_body

    def test_restart_re_renders_settings_json_from_the_written_config(self, admin_state):
        """A change to config.yml reaches settings.json at the next start: the
        entrypoint re-renders it, as root, once.

        This is the property the whole split rests on — the render zone stays
        unwritable by the agent AND still tracks config.yml — so it is asserted
        on the file's bytes, plus the entrypoint's own report of what it
        re-rendered.
        """
        assert admin_state.root_write.returncode == 0, (
            f"{admin_state.root_write.stdout}\n{admin_state.root_write.stderr}"
        )
        assert admin_state.settings_after != admin_state.settings_before, (
            "settings.json did not change across the restart; the entrypoint "
            f"regen did not pick up the config write:\n{admin_state.logs[-4000:]}"
        )
        assert "regenerated" in admin_state.logs and ".claude/settings.json" in admin_state.logs, (
            f"the entrypoint did not report re-rendering settings.json:\n{admin_state.logs[-4000:]}"
        )
        before_allow = json.loads(admin_state.settings_before)["permissions"]["allow"]
        after_allow = json.loads(admin_state.settings_after)["permissions"]["allow"]
        assert "Task(channel-finder)" in before_allow, (
            "the drift key did not shape the image's rendered permission "
            "surface, so this test would pass on a render that never changed"
        )
        assert "Task(channel-finder)" not in after_allow, (
            "the disabled agent is still in the rendered permission surface"
        )

    def test_the_entrypoint_leaves_the_spool_writable_by_the_runtime_user(self, admin_state):
        """Whoever creates the identity's spool directory first decides who can
        spool into it.

        A root step of the entrypoint can be the FIRST writer into
        ``var/spool/<identity>/`` on a fresh deployment. Its own records go to a
        segment of its own — a process appends only to a segment it created —
        but root and the app user share the DIRECTORY, and a root-owned
        directory without group write would leave the server, as uid 1000,
        unable to start a segment at all. The writer never raises, so every
        later refusal would be dropped in silence: the exact failure the audit
        trail exists to prevent.

        Two shapes pass, and both are the invariant rather than a patch: the
        directory is handed back to the agent user (the state zone is theirs by
        construction — the image chowns ``var/`` wholesale), or it is the
        group-shared setgid directory a bind-mounted spool is provisioned as,
        which the hand-back deliberately prunes and the entrypoint joins by
        group instead.
        """
        assert admin_state.audit_owner.returncode == 0, (
            f"no spool identity directory after the restart: {admin_state.audit_owner.stderr}"
        )
        owner, _group, mode = admin_state.audit_owner.stdout.split()[:3]
        group_writable = int(mode[-2]) & 0o2 != 0
        assert owner == "osprey" or group_writable, (
            "the spool directory is root-owned with no group write, so the server "
            "cannot spool a record in it and every refusal it makes is silently "
            f"lost: {admin_state.audit_owner.stdout!r}"
        )


# ── multi-user seeding: render-zone target and owners ────────────────────────


@pytest.fixture(scope="module")
def seeded_container(admin_image, preset_repo: Path, rendered_config: dict):
    """Seed one roster user's live container, exactly as ``osprey up`` does.

    The admin image is reused rather than a third one built: carol is the
    roster's admin-render user, so her resolved ``container_project_dir`` IS
    this image's project by construction — which keeps the seeding assertions
    on the real catalog and the real roster instead of a hand-made config.

    The container is named the way the compose service names it, because
    ``seed_user_containers`` finds its target by that name and nothing else —
    so the name is made unique by giving the seeding a config whose
    ``project_name`` is unique to this run. The render's own project name is
    the one a real deployment of this preset on the developer's machine may
    already use, so the compose-dictated ``<project>-web-carol`` could collide
    with it; a developer running one would otherwise silently lose this whole
    class to a skip. Overriding the project name keeps both properties: the
    test never touches a container it did not create, and it always runs.

    Only carol's render is seeded, and it names its own ``project``, so the
    override cannot reach the project path — the project name feeds
    ``resolve_cards`` solely as the default for a render that names none.
    Asserted below rather than assumed.
    """
    tag, project = admin_image
    user = "carol"
    rendered_config = copy.deepcopy(rendered_config)
    web_terminals = rendered_config["modules"]["web_terminals"]
    tier = next(u for u in web_terminals["users"] if u["name"] == user)["tier"]
    assert web_terminals["renders"][tier]["project"] == project, (
        "this fixture reuses the admin image for the seeding target; the "
        "roster no longer maps carol onto it"
    )

    rendered_config["project_name"] = f"{TAG_PREFIX}-{uuid.uuid4().hex[:8]}"
    assert web_terminals["renders"][tier]["project"] == project, (
        "the project-name override changed the render's project; it is only "
        "supposed to be the default for a render that names none"
    )
    name = web_container_name(resolve_project_name(rendered_config), user)
    skill = "e2e-privsplit-probe"

    context_dir = preset_repo / "build" / "docker" / "web-terminal-context"
    assert (context_dir / "base.md").is_file(), f"no rendered overlay tree at {context_dir}"
    skill_dir = context_dir / user / "skills" / skill
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: e2e-privsplit-probe\ndescription: seeding probe\n---\n", encoding="utf-8"
    )

    volume = f"{TAG_PREFIX}-seed-{uuid.uuid4().hex[:8]}"
    # Still refuse to reclaim a name that is somehow taken -- `docker rm -f`
    # here would delete somebody's running terminal to make room for a test --
    # but with a run-unique project name this is a genuine "should never happen",
    # so it fails rather than skipping. A skip here used to hide the entire
    # class on any host running this preset.
    existing = _docker("ps", "-aq", "--filter", f"name=^{name}$", timeout=60)
    assert not existing.stdout.strip(), (
        f"a container named {name} already exists on this host; the name carries "
        "a per-run unique project name, so this is a collision that should not be "
        "possible, and this test will not remove a container it did not create"
    )
    run = _docker(
        "run",
        "-d",
        "--name",
        name,
        "-v",
        f"{volume}:{CLAUDE_CONFIG_DIR}",
        "-e",
        f"CLAUDE_CONFIG_DIR={CLAUDE_CONFIG_DIR}",
        tag,
        "sleep",
        "infinity",
        timeout=120,
    )
    assert run.returncode == 0, f"docker run failed: {run.stderr}"
    try:
        # Wait for the entrypoint's startup maintenance to finish and hand over.
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if "dropping privileges" in _logs(name):
                break
            time.sleep(1.0)
        else:
            pytest.fail(f"seeding container never reached the privilege drop:\n{_logs(name)}")

        seed_user_containers(
            rendered_config,
            user=user,
            env=dict(os.environ),
            config_path=preset_repo / "build" / "config.yml",
        )
        yield SimpleNamespace(
            cid=name,
            project=project,
            root=f"/app/{project}",
            skills_dir=f"/app/{project}/build/.claude/skills",
            skill=skill,
        )
    finally:
        _docker("rm", "-f", name, timeout=120)
        _docker("volume", "rm", "-f", volume, timeout=60)


class TestMultiUserSeeding:
    """Where a seeded skill lands, and who owns what it lands in."""

    def test_seeded_skills_land_in_the_render_zone_root_owned(self, seeded_container):
        """The skills target is inside the render zone, so it is root-owned:
        a render-zone file the runtime user could rewrite would let one session
        edit the skills the next session loads."""
        stat = _exec(seeded_container.cid, "stat", "-c", "%U", seeded_container.skills_dir)
        assert stat.returncode == 0, f"no seeded skills dir: {stat.stderr}"
        assert stat.stdout.strip() == "root"

        owners = _exec(
            seeded_container.cid,
            "find",
            f"{seeded_container.skills_dir}/{seeded_container.skill}",
            "!",
            "-user",
            "root",
        )
        assert owners.returncode == 0, owners.stderr
        assert not owners.stdout.strip(), f"non-root paths under the seeded skill:\n{owners.stdout}"

    def test_the_claude_config_volume_is_owned_by_the_runtime_uid(self, seeded_container):
        """The other side of the same seed: the per-user volume is root-owned
        until its first chown, and the agent's user has to own it to use it.
        Asserted numerically — the seeding reads ``OSPREY_RUNTIME_UID`` out of
        the image rather than guessing, and 1000 is what that variable says."""
        stat = _exec(seeded_container.cid, "stat", "-c", "%u:%g", CLAUDE_CONFIG_DIR)
        assert stat.returncode == 0, stat.stderr
        assert stat.stdout.strip() == "1000:1000"

    def test_seeded_context_lands_in_the_render_zone_root_owned(self, seeded_container):
        """The user's context is a project rule in the render zone, where a
        ``--setting-sources project`` launch reads it, and root-owned like the
        skills beside it; nothing is left in the user scope, which no launch
        reads."""
        rule = f"{seeded_container.root}/build/.claude/rules/web-terminal-context.md"
        stat = _exec(seeded_container.cid, "stat", "-c", "%U", rule)
        assert stat.returncode == 0, f"no seeded context: {stat.stderr}"
        assert stat.stdout.strip() == "root"

        retired = _exec(seeded_container.cid, "test", "-e", f"{CLAUDE_CONFIG_DIR}/CLAUDE.md")
        assert retired.returncode != 0, "a CLAUDE.md is still seeded into the user scope"

    def test_a_seeded_skill_is_visible_from_the_agents_project_cwd(self, seeded_container):
        """The regression guard, asked the way the CLI asks it.

        The launcher runs Claude Code with ``--setting-sources project`` after
        chdir-ing into ``<container_project_dir>/build``, so a skill anywhere
        else — ``$CLAUDE_CONFIG_DIR/skills``, or the repo root's ``.claude/`` —
        is loaded by nothing. Resolved from that cwd, as that user, relative:
        an absolute path would pass for a skill the agent cannot see.
        """
        seen = _docker(
            "exec",
            "-u",
            "1000",
            "-w",
            f"{seeded_container.root}/build",
            seeded_container.cid,
            "test",
            "-f",
            f".claude/skills/{seeded_container.skill}/SKILL.md",
            timeout=60,
        )
        assert seen.returncode == 0, (
            "the seeded skill is not visible from the agent's project cwd — it "
            "landed outside the scope --setting-sources project loads"
        )


# ── per-card control identity: uid 1000 answers to a person ─────────────────

#: The person the identity container is started as. A roster-shaped name that
#: is in no base-image account list, so the module's own refusals never fire.
IDENTITY = "alice"

#: Foreign gids for the two group-shared binds the identity container gets. Not
#: present in the image's ``/etc/group``, so the entrypoint's join has to CREATE
#: the group and add ``osprey`` to it — and the identity rewrite then has to
#: carry that membership over to the identity's name, or ``gosu 1000`` (which
#: resolves uid 1000 to the identity and asks ``initgroups`` for ITS groups)
#: would drop the very directories the card writes its records into.
SPOOL_GID = 4242
CONTEXT_GID = 4343

#: The in-container probe. Fed to the image's python on stdin, never collected.
_PROBE_SCRIPT = Path(__file__).with_name("_ca_client_name_sniffer.py")


def _wait_for_drops(cid: str, count: int, timeout: float = 120) -> str:
    """Wait until the entrypoint has reached its privilege drop *count* times.

    ``docker logs`` accumulates across restarts, so the count is how a restart
    is told apart from the first boot. Fails with the log when the container
    exits instead — an identity the entrypoint refuses to apply is exactly that.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        logs = _logs(cid)
        if logs.count("dropping privileges") >= count:
            return logs
        if not _is_running(cid):
            pytest.fail(f"container exited before its privilege drop:\n{logs[-4000:]}")
        time.sleep(1.0)
    pytest.fail(f"container never reached privilege drop #{count}:\n{_logs(cid)[-4000:]}")


def _probe(cid: str, mode: str) -> dict:
    """Run the wire probe in *cid* as root, its client dropped to ``osprey``."""
    run = subprocess.run(
        ["docker", "exec", "-i", "-u", "0", cid, "python", "-", mode, "--user", "osprey"],
        capture_output=True,
        text=True,
        input=_PROBE_SCRIPT.read_text(encoding="utf-8"),
        timeout=RUN_TIMEOUT,
    )
    marker = {"ca": "__CA_CLIENT_NAME__", "pva": "__PVA_ACCOUNT__"}[mode]
    lines = [line for line in run.stdout.splitlines() if line.startswith(marker)]
    assert run.returncode == 0 and lines, (
        f"the {mode} probe failed (exit {run.returncode}):\n--- stdout ---\n"
        f"{run.stdout[-4000:]}\n--- stderr ---\n{run.stderr[-4000:]}"
    )
    return json.loads(lines[0][len(marker) :])


def _run_sleeper(tag: str, *extra: str) -> str:
    """Start *tag* on ``sleep infinity`` through the real entrypoint; wait for the drop."""
    name = f"{TAG_PREFIX}-{uuid.uuid4().hex[:8]}"
    run = _docker("run", "-d", "--name", name, *extra, tag, "sleep", "infinity", timeout=120)
    assert run.returncode == 0, f"docker run failed: {run.stderr}"
    return name


def _group_volume(tag: str, gid: int) -> str:
    """A named volume whose root is ``root:<gid>`` mode 2770, like a provisioned bind.

    Prepared in a throwaway container rather than on the host, because a
    host-side ``chgrp`` to an arbitrary gid needs root, and Docker Desktop
    remaps a bind's ownership on the way in anyway. A volume keeps the gid the
    container sees exactly the gid the test chose.
    """
    volume = f"{TAG_PREFIX}-gid{gid}-{uuid.uuid4().hex[:8]}"
    prep = _docker(
        "run",
        "--rm",
        "--entrypoint",
        "sh",
        "-v",
        f"{volume}:/mnt/prep",
        tag,
        "-c",
        f"chown 0:{gid} /mnt/prep && chmod 2770 /mnt/prep",
        timeout=120,
    )
    assert prep.returncode == 0, f"could not prepare volume {volume}: {prep.stderr}"
    return volume


@pytest.fixture(scope="class")
def identity_containers(ro_image, tmp_path_factory):
    """An identity container (``alice``) and a plain one, from the same image.

    The identity container is started by hand with the env/mount contract the
    walled web-terminal compose emits for a card that carries a
    ``control_identity``: ``OSPREY_CONTROL_IDENTITY``, the module path in
    ``OSPREY_CONTROL_IDENTITY_MODULE``, and the script with its catalog
    closure staged into one directory and bound read-only. The directory is
    staged from THIS tree, so the rewrite under test is the local one whatever
    the image carries, and the script's sibling import resolves from that
    read-only directory alone. Two
    group-shared binds with foreign gids stand in for the spool and
    control-context directories, so the join-then-rewrite order is exercised
    on real memberships.

    ``sleep infinity`` rather than the server CMD: every assertion here is about
    the account database the entrypoint left behind and the name a dropped
    process resolves, and the entrypoint wraps any command identically.
    """
    from osprey.agent_runner.build_artifacts import BuildArtifactCatalog
    from osprey.cli.templates.manager import TemplateManager
    from osprey.deployment import control_identity

    tag, project = ro_image
    root = f"/app/{project}"
    spool_dir = f"{root}/var/spool/{IDENTITY}"
    context_dir = f"{root}/var/agent_data/control_target/{IDENTITY}"
    staged_dir = tmp_path_factory.mktemp("control-identity")
    files = BuildArtifactCatalog.default().files_beside(
        "control-identity", TemplateManager().template_root
    )
    for name, source in files.items():
        (staged_dir / name).write_bytes(source.read_bytes())
    module_path = control_identity.CONTROL_IDENTITY_CONTAINER_PATH
    staged_path = control_identity.CONTROL_IDENTITY_CONTAINER_DIR

    volumes: list[str] = []
    names: list[str] = []
    try:
        volumes.append(_group_volume(tag, SPOOL_GID))
        volumes.append(_group_volume(tag, CONTEXT_GID))
        names.append(
            _run_sleeper(
                tag,
                "-e",
                f"OSPREY_CONTROL_IDENTITY={IDENTITY}",
                "-e",
                f"OSPREY_CONTROL_IDENTITY_MODULE={module_path}",
                "-v",
                f"{staged_dir}:{staged_path}:ro",
                "-v",
                f"{volumes[0]}:{spool_dir}",
                "-e",
                f"OSPREY_SPOOL_DIR={spool_dir}",
                "-v",
                f"{volumes[1]}:{context_dir}",
                "-e",
                f"OSPREY_CONTROL_CONTEXT_DIR={context_dir}",
            )
        )
        names.append(_run_sleeper(tag))
        identity_logs = _wait_for_drops(names[0], 1)
        _wait_for_drops(names[1], 1)
        yield SimpleNamespace(
            cid=names[0],
            plain=names[1],
            root=root,
            spool_dir=spool_dir,
            context_dir=context_dir,
            logs=identity_logs,
        )
    finally:
        for name in names:
            _docker("rm", "-f", name, timeout=120)
        for volume in volumes:
            _docker("volume", "rm", "-f", volume, timeout=60)


def _passwd_lines(cid: str) -> list[list[str]]:
    cat = _exec(cid, "cat", "/etc/passwd")
    assert cat.returncode == 0, cat.stderr
    return [line.split(":") for line in cat.stdout.splitlines() if line.count(":") == 6]


class TestControlIdentity:
    """A card's uid 1000 answers to its person, on disk and on the wire.

    The identity is a NAME, never a uid: every file stays owned by 1000, the
    ``osprey`` account still resolves, and only what ``getpwuid(1000)``
    answers changes — which is what EPICS clients put on the wire as the
    account an IOC or gateway attributes a write to.
    """

    def test_the_entrypoint_applied_the_identity_before_the_drop(self, identity_containers):
        logs = identity_containers.logs
        applied = f"control identity: uid 1000 is '{IDENTITY}'"
        assert applied in logs, logs[-4000:]
        assert logs.index(applied) < logs.index("dropping privileges"), logs[-4000:]

    def test_uid_1000_is_the_identity_and_osprey_still_resolves(self, identity_containers):
        """``getpwuid`` answers the identity; ``getpwnam("osprey")`` still
        answers uid 1000, so everything that names the account keeps working."""
        by_uid = _exec(identity_containers.cid, "getent", "passwd", "1000")
        assert by_uid.returncode == 0, by_uid.stderr
        assert by_uid.stdout.split(":")[0] == IDENTITY, by_uid.stdout

        by_name = _exec(identity_containers.cid, "getent", "passwd", "osprey")
        assert by_name.returncode == 0, by_name.stderr
        assert by_name.stdout.split(":")[2] == "1000", by_name.stdout

    def test_ownership_is_unchanged_by_number(self, identity_containers):
        """The state zone is still uid 1000's — only the name printed for it
        moved. A file the dropped process creates is 1000 as well."""
        state = f"{identity_containers.root}/var"
        numeric = _exec(identity_containers.cid, "stat", "-c", "%u:%g", state)
        assert numeric.returncode == 0, numeric.stderr
        assert numeric.stdout.strip() == "1000:1000", numeric.stdout
        named = _exec(identity_containers.cid, "stat", "-c", "%U", state)
        assert named.stdout.strip() == IDENTITY, named.stdout

        probe = f"{identity_containers.spool_dir}/e2e-identity-probe"
        touch = _exec(identity_containers.cid, "gosu", "osprey", "touch", probe)
        assert touch.returncode == 0, (
            f"the dropped user cannot write its spool bind:\n{touch.stderr}"
        )
        owner = _exec(identity_containers.cid, "stat", "-c", "%u:%g", probe)
        assert owner.stdout.strip() == f"1000:{SPOOL_GID}", owner.stdout

    @pytest.mark.parametrize("spelling", ["osprey", "1000"])
    def test_both_gosu_spellings_carry_the_mount_gids(self, identity_containers, spelling):
        """``gosu osprey`` initgroups by the canonical name; ``gosu 1000``
        resolves the uid to the identity and initgroups by THAT name. Both
        have to land in the mounts' groups, or one spelling loses the binds."""
        ids = _exec(identity_containers.cid, "gosu", spelling, "id", "-G")
        assert ids.returncode == 0, ids.stderr
        gids = set(ids.stdout.split())
        assert {str(SPOOL_GID), str(CONTEXT_GID)} <= gids, (
            f"`gosu {spelling} id -G` lacks a mount gid: {ids.stdout!r}\n"
            f"{identity_containers.logs[-4000:]}"
        )

    @pytest.mark.parametrize("spelling", ["osprey", "1000"])
    def test_getpwuid_under_gosu_is_the_identity(self, identity_containers, spelling):
        """The lookup every EPICS client makes for its account name."""
        run = _exec(
            identity_containers.cid,
            "gosu",
            spelling,
            "python",
            "-c",
            "import os, pwd; print(pwd.getpwuid(os.getuid()).pw_name)",
        )
        assert run.returncode == 0, run.stderr
        assert run.stdout.strip() == IDENTITY, run.stdout

    def test_base_image_accounts_cover_the_image(self, identity_containers):
        """Roster lint refuses a name in ``BASE_IMAGE_ACCOUNTS`` because the
        rewrite cannot take a name the image already has. That only holds
        while the set really lists the image's accounts — asked of the plain
        container, whose passwd is the image's own."""
        from osprey.deployment.control_identity import BASE_IMAGE_ACCOUNTS

        names = {fields[0] for fields in _passwd_lines(identity_containers.plain)}
        assert {"root", "osprey"} <= names, names
        missing = names - {"root", "osprey"} - BASE_IMAGE_ACCOUNTS
        assert not missing, f"image accounts absent from BASE_IMAGE_ACCOUNTS: {sorted(missing)}"

    def test_the_ca_client_name_on_the_wire_is_the_identity(self, identity_containers):
        """The proof the feature exists for: libca's CLIENT_NAME message."""
        seen = _probe(identity_containers.cid, "ca")
        assert seen["client_name"] == IDENTITY, seen

    def test_a_plain_container_sends_osprey(self, identity_containers):
        """The control: without an identity the same probe reads ``osprey``,
        so the identity result above is the rewrite's doing, not the probe's."""
        seen = _probe(identity_containers.plain, "ca")
        assert seen["client_name"] == "osprey", seen

    def test_the_pva_account_is_the_identity(self, identity_containers):
        """PVA puts carry the account too; a ``SharedPV`` server reads it back."""
        seen = _probe(identity_containers.cid, "pva")
        assert seen["account"] == IDENTITY, seen

    def test_a_restart_leaves_exactly_one_identity_line(self, identity_containers):
        """The entrypoint re-applies on every start; the rewrite is idempotent.
        Last in the class, because it restarts the container the others read."""
        restart = _docker("restart", "-t", "2", identity_containers.cid, timeout=120)
        assert restart.returncode == 0, restart.stderr
        logs = _wait_for_drops(identity_containers.cid, 2)
        assert logs.count(f"control identity: uid 1000 is '{IDENTITY}'") == 2, logs[-4000:]

        lines = _passwd_lines(identity_containers.cid)
        assert [fields[0] for fields in lines].count(IDENTITY) == 1, lines
        assert [fields[0] for fields in lines if fields[2] == "1000"] == [IDENTITY, "osprey"], lines

        group = _exec(identity_containers.cid, "cat", "/etc/group")
        assert group.returncode == 0, group.stderr
        for line in group.stdout.splitlines():
            members = line.rsplit(":", 1)[-1].split(",")
            assert members.count(IDENTITY) <= 1, f"duplicated membership: {line}"

        by_uid = _exec(identity_containers.cid, "getent", "passwd", "1000")
        assert by_uid.stdout.split(":")[0] == IDENTITY, by_uid.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
