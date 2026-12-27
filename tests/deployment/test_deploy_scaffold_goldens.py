"""The deploy-scaffolding templates, rendered against a registry deployment.

``goldens/exemplar-profile/`` is a second reference deployment, and it earns its
place by being the one the feature's own exemplar is not: it names a registry,
declares a service with a Dockerfile, and therefore exercises the images stage
and the registry credential that the exemplar's ``image_source: local`` never
reaches.

The byte specification lives elsewhere: the three-zone exemplar in
``tests/fixtures/lifecycle_repo.py``, which
``tests/cli/test_emitted_artifacts_clean.py`` holds the templates to byte for
byte. A second, hand-built reference deployment beside this file would mean
keeping two specifications, which is one more than a specification can be.

So what is asserted here is behaviour rather than bytes: the branches a
registry turns on, and the security properties that hold whatever the profile
says. A pipeline that assembled ``.env.users`` itself, from a heredoc of
masked CI variables, would need tests policing which tokens the heredoc may
name. This pipeline assembles nothing: the deploy host runs
``osprey users env`` against its own ``.env``, and the single
allowlist in ``osprey.deployment.web_terminals.env_production`` decides what
lands in that file. What this module pins is the absence half — no secret may
reach a file, or the deploy host's command line, from here.
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

import osprey
from osprey.cli.build_profile_deploy import (
    SUPPORTED_CI_PLATFORMS,
    DeployConfig,
    parse_deploy_block,
)
from osprey.cli.deploy_scaffold_templates import (
    CI_TEMPLATES,
    VERIFY_TEMPLATE,
    build_ci_context,
    build_verify_context,
    render,
    service_image_names,
)
from osprey.upgrade.stamp import DEPLOYMENT_STAMP, current_deployment_format, write_deployment_stamp
from tests.cli.test_emitted_artifacts_clean import _nonzero_exits

GOLDENS = Path(__file__).parent / "goldens"
EXEMPLAR_DIR = GOLDENS / "exemplar-profile"

#: Passed in place of the installed version so a render does not change with the
#: release the test happens to run under.
FROZEN_VERSION = "OSPREY_VERSION"

#: The deployment repo's directory name. It is the deployment's name, and the
#: pipeline's title falls back to it; no emitted path keys off it any more.
REPO_NAME = "demo-facility"


@pytest.fixture(scope="module")
def exemplar() -> dict[str, Any]:
    """The exemplar profile, as the scaffolder reads it."""
    return yaml.safe_load((EXEMPLAR_DIR / "profile.yml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def exemplar_deploy(exemplar: dict[str, Any]) -> DeployConfig:
    """The exemplar's parsed ``deploy:`` block."""
    deploy = parse_deploy_block(exemplar)
    assert deploy is not None, "the exemplar profile must declare a deploy block"
    return deploy


def render_ci(
    profile: dict[str, Any],
    deploy: DeployConfig,
    profile_dir: Path = EXEMPLAR_DIR,
    version: str = FROZEN_VERSION,
) -> str:
    """Render the pipeline for a profile."""
    context = build_ci_context(profile, deploy, profile_dir, REPO_NAME, version)
    return render(CI_TEMPLATES[deploy.ci], context)


@pytest.fixture(scope="module")
def rendered_ci(exemplar: dict[str, Any], exemplar_deploy: DeployConfig) -> str:
    """The pipeline the exemplar renders."""
    return render_ci(exemplar, exemplar_deploy)


@pytest.fixture(scope="module")
def rendered_verify(exemplar: dict[str, Any]) -> str:
    """The health check the exemplar renders."""
    return render(VERIFY_TEMPLATE, build_verify_context(exemplar, FROZEN_VERSION))


@pytest.fixture(scope="module")
def remote_script(rendered_ci: str) -> str:
    """The body of the deploy job's ``<<REMOTE`` heredoc.

    The heredoc is unquoted, so every ``$NAME`` inside it is expanded by the
    CI runner and travels to the deploy host as literal text on a command
    line. That makes it the one place in the pipeline where a masked variable
    could leak, which is why the security tests read it on its own.
    """
    match = re.search(r"<<REMOTE\n(.*?)\n\s*REMOTE\n", rendered_ci, re.DOTALL)
    assert match, "could not locate the deploy job's remote heredoc"
    return match.group(1)


# ── The provenance stamp ─────────────────────────────────────────────────────


def test_installed_version_is_the_only_value_that_moves_with_a_release(
    exemplar: dict[str, Any], exemplar_deploy: DeployConfig, rendered_ci: str, rendered_verify: str
) -> None:
    """Two renders of one profile differ in exactly the ``osprey-version:`` line.

    The scaffolder normalizes that line away before deciding whether a re-emit
    would change anything, so an upgrade rewrites neither file. A second
    release-dependent value anywhere in either template would be masked by that
    same normalization and would silently stop re-emission from noticing a real
    change.
    """
    live = (
        (rendered_ci, render_ci(exemplar, exemplar_deploy, version=osprey.__version__)),
        (
            rendered_verify,
            render(VERIFY_TEMPLATE, build_verify_context(exemplar, osprey.__version__)),
        ),
    )
    for frozen, current in live:
        differing = [
            (left, right)
            for left, right in zip(frozen.splitlines(), current.splitlines(), strict=True)
            if left != right
        ]
        assert differing == [
            (f"# osprey-version: {FROZEN_VERSION}", f"# osprey-version: {osprey.__version__}")
        ]


def test_the_byte_specification_lives_with_the_exemplar() -> None:
    """No hand-built goldens live here, and none may come back.

    They belong to the retired ``profile/`` layout, and a repo carrying both
    them and the three-zone exemplar would carry two specifications free to
    disagree. The bytes are pinned in ``tests/cli/test_emitted_artifacts_clean.py``
    against ``tests/fixtures/lifecycle_repo.py``; this asserts the pair has not
    quietly reappeared beside a suite that does not read it.
    """
    assert not (GOLDENS / "gitlab-ci.yml").exists()
    assert not (GOLDENS / "verify.sh").exists()
    assert EXEMPLAR_DIR.is_dir(), "the registry-flavoured profile is still read here"


# ── Template lookup ──────────────────────────────────────────────────────────


def test_golden_exemplar_is_unaffected_by_the_seeded_history(exemplar: dict[str, Any]) -> None:
    """The exemplar is a deployment with no start set, and it stays one.

    Seeding a sidebar history is the demo preset's default, never a
    key a deployment without a start set acquires: the exemplar names no
    ``simulation.default_scenarios`` and no ``demo-history``.
    """
    config = exemplar["config"]
    assert "simulation.default_scenarios" not in config
    assert "default_scenarios" not in (config.get("simulation") or {})
    text = (EXEMPLAR_DIR / "profile.yml").read_text(encoding="utf-8")
    assert "demo-history" not in text


def test_every_supported_platform_has_a_template() -> None:
    """``deploy.ci`` accepts exactly the platforms with a shipped pipeline."""
    assert set(CI_TEMPLATES) == set(SUPPORTED_CI_PLATFORMS)
    assert CI_TEMPLATES["gitlab"] == "gitlab-ci.yml.j2"


# ── Per-service image jobs ───────────────────────────────────────────────────


def test_profile_owned_service_gets_an_image_job(rendered_ci: str) -> None:
    """The facility's own Dockerfile-carrying service earns a build job."""
    assert "image:facility-mcp:" in rendered_ci
    assert "extends: .service-image" in rendered_ci
    # The build context is the source zone's own ops/services/ — not a copy
    # under build/, which the render would have to succeed first to produce.
    assert '"ops/services/$SERVICE"' in rendered_ci


def test_packaged_service_directory_gets_no_image_job(
    exemplar: dict[str, Any], exemplar_deploy: DeployConfig, tmp_path: Path
) -> None:
    """A copied packaged service earns no job, Dockerfile or not.

    A materialized profile carries the virtual accelerator's service directory,
    Dockerfile included, but the framework builds that image from its own
    upstream. Only what the profile's ``services:`` block declares is the
    facility's to build.
    """
    profile_dir = tmp_path / "profile"
    services = profile_dir / "ops" / "services"
    (services / "facility-mcp").mkdir(parents=True)
    (services / "facility-mcp" / "Dockerfile").write_text("FROM scratch\n")
    (services / "virtual_accelerator").mkdir(parents=True)
    (services / "virtual_accelerator" / "Dockerfile").write_text("FROM scratch\n")

    assert service_image_names(exemplar, profile_dir) == ["facility-mcp"]
    rendered = render_ci(exemplar, exemplar_deploy, profile_dir=profile_dir)
    assert "image:facility-mcp:" in rendered
    assert "virtual_accelerator" not in rendered


# ── Pipeline contract ────────────────────────────────────────────────────────


def test_pipeline_runs_the_expected_osprey_commands(rendered_ci: str) -> None:
    """The ``osprey`` invocations are the ones the deployment story promises.

    Every one is bare. The repo IS the deployment, so each verb walks up to the
    profile from wherever it is run and needs no argument to say which one it
    means — which is also what makes the pipeline and a laptop run the same
    commands.
    """
    invocations = re.findall(r"^\s*(?:- )?(osprey .+)$", rendered_ci, re.MULTILINE)
    assert invocations == [
        "osprey validate",
        "osprey build --skip-lifecycle --skip-deps",
        "osprey build",
        "osprey users env --output .env.users",
        "osprey up -d",
    ]
    assert " -o " not in rendered_ci


def test_ci_extra_include_is_guarded_by_exists(rendered_ci: str) -> None:
    """The facility's own jobs are included, but a deleted file is not fatal."""
    pipeline = yaml.safe_load(rendered_ci)
    assert pipeline["include"] == [
        {"local": "ops/ci-extra.yml", "rules": [{"exists": ["ops/ci-extra.yml"]}]}
    ]


#: D5's install block, the one ``render-build`` before_script item that installs
#: OSPREY: the release the deployment stamp records, read when the job runs.
STAMP_INSTALL = (
    """OSPREY_RELEASE=$(sed -n 's/^osprey_release: "\\(.*\\)"$/\\1/p' .osprey/format 2>/dev/null || true)\n"""
    'test -n "$OSPREY_RELEASE" || { echo ".osprey/format records no released OSPREY; run osprey '
    'upgrade with a released osprey-framework and commit .osprey/format"; exit 1; }\n'
    'case "$OSPREY_RELEASE" in *a[0-9]*|*b[0-9]*|*rc[0-9]*) PRE=--pre ;; *) PRE= ;; esac\n'
    'pip install --no-cache-dir $PRE "osprey-framework==$OSPREY_RELEASE"\n'
)

NO_RELEASE_SENTENCE = (
    ".osprey/format records no released OSPREY; run osprey upgrade with a released "
    "osprey-framework and commit .osprey/format"
)


def _install_item(rendered: str) -> str:
    """The ``render-build`` before_script item that installs OSPREY, from the parsed pipeline."""
    items = yaml.safe_load(rendered)["render-build"]["before_script"]
    installs = [item for item in items if "osprey-framework" in item]
    assert len(installs) == 1, installs
    return installs[0]


def _run_install(block: str, repo: Path, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Run *block* under ``sh -e`` in *repo*, with a ``pip`` that prints its arguments."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    pip = bin_dir / "pip"
    pip.write_text('#!/bin/sh\necho "pip $*"\n', encoding="utf-8")
    pip.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    return subprocess.run(
        ["sh", "-e", "-c", block],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_pipeline_names_no_osprey_version(rendered_ci: str) -> None:
    """The pipeline carries no version: what it installs is read from the stamp."""
    assert re.search(r"osprey-framework\s*(==|>=|<=|~=|!=|>|<)\s*\d", rendered_ci) is None
    assert "requires_osprey_version" not in rendered_ci
    yaml.safe_load(rendered_ci)


def test_render_build_installs_the_release_the_stamp_records(rendered_ci: str) -> None:
    """The install item, as GitLab parses it, is D5's stamp read and nothing else."""
    assert _install_item(rendered_ci) == STAMP_INSTALL


@pytest.mark.parametrize(
    ("release", "expected"),
    [
        ("2026.12.0", "pip install --no-cache-dir osprey-framework==2026.12.0"),
        ("2026.12.0b1", "pip install --no-cache-dir --pre osprey-framework==2026.12.0b1"),
        ("2026.12.0rc1", "pip install --no-cache-dir --pre osprey-framework==2026.12.0rc1"),
        ("2027.1.2", "pip install --no-cache-dir osprey-framework==2027.1.2"),
    ],
)
def test_the_install_reads_a_product_written_stamp(
    rendered_ci: str, tmp_path: Path, release: str, expected: str
) -> None:
    """Against a stamp the product wrote, the job installs exactly that release.

    A pre-release adds ``--pre``, which lets the resolve take the
    ``osprey-connectors`` pre-release beside it; a stable release adds nothing.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    write_deployment_stamp(repo, current_deployment_format(), release=release)

    result = _run_install(_install_item(rendered_ci), repo, tmp_path)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_a_stamp_without_a_release_fails_the_job(rendered_ci: str, tmp_path: Path) -> None:
    """No recorded release installs nothing, rather than the newest."""
    repo = tmp_path / "repo"
    repo.mkdir()
    write_deployment_stamp(repo, current_deployment_format(), release=None)
    assert "osprey_release" not in (repo / DEPLOYMENT_STAMP).read_text(encoding="utf-8")

    result = _run_install(_install_item(rendered_ci), repo, tmp_path)

    assert result.returncode != 0
    assert NO_RELEASE_SENTENCE in result.stdout
    assert "pip install" not in result.stdout


def test_a_missing_stamp_fails_the_job(rendered_ci: str, tmp_path: Path) -> None:
    """GitLab's errexit shell still reaches the sentence when the file is absent."""
    repo = tmp_path / "repo"
    repo.mkdir()

    result = _run_install(_install_item(rendered_ci), repo, tmp_path)

    assert result.returncode != 0
    assert NO_RELEASE_SENTENCE in result.stdout
    assert "pip install" not in result.stdout


# ── External projects ────────────────────────────────────────────────────────


def test_exemplar_render_carries_no_trace_of_external_projects(rendered_ci: str) -> None:
    """A profile declaring none must render as though the feature did not exist."""
    assert "external" not in rendered_ci


def test_declared_external_projects_get_their_own_jobs(exemplar: dict[str, Any]) -> None:
    """Each external project is proved pullable while there is time to rotate."""
    profile = copy.deepcopy(exemplar)
    profile["deploy"]["external_projects"] = [
        {
            "name": "beamline-tools",
            "url": "registry.example.org/beamline",
            "image": "tools:latest",
            "token_env_var": "BEAMLINE_PULL_TOKEN",
        }
    ]
    deploy = parse_deploy_block(profile)
    assert deploy is not None
    rendered = render_ci(profile, deploy)

    assert "external:beamline-tools:" in rendered
    assert 'docker pull "registry.example.org/beamline/tools:latest"' in rendered
    assert "BEAMLINE_PULL_TOKEN" in rendered
    yaml.safe_load(rendered)


# ── The health check ─────────────────────────────────────────────────────────


def test_probe_group_filter_is_not_named_groups(rendered_verify: str) -> None:
    """The filter variable must not be ``GROUPS``.

    Bash owns ``GROUPS`` — assigning to it is silently ignored, so the rename
    would leave every ``wants`` call false. The script exits 0 either way, and
    a health check that runs no probes reports perfect health.
    """
    assert 'PROBE_GROUPS="${SELECTED:-containers services web}"' in rendered_verify
    assert not re.search(r"^\s*GROUPS=", rendered_verify, re.MULTILINE)
    assert not re.search(r"\$\{?GROUPS\b", rendered_verify)


def test_health_check_probes_every_deployed_service(rendered_verify: str) -> None:
    """The services this facility runs each get a probe.

    The exemplar names no ``port_base``, so the facility's own MCP server is
    probed at the first port of the facility band in the default block, and
    Channel Access at 5064 is the one port a block never moves.
    """
    assert "probe_tcp  'virtual-accelerator: Channel Access on 5064'  localhost 5064" in (
        rendered_verify
    )
    assert "'facility-mcp: machine status on 10900'" in rendered_verify


def test_health_check_drops_the_web_group_when_there_are_no_terminals(
    exemplar: dict[str, Any],
) -> None:
    """A single-user deployment gets a script with nothing to explain away."""
    profile = copy.deepcopy(exemplar)
    profile["config"]["modules.web_terminals"]["enabled"] = False
    rendered = render(VERIFY_TEMPLATE, build_verify_context(profile, FROZEN_VERSION))

    assert 'PROBE_GROUPS="${SELECTED:-containers services}"' in rendered
    assert "Web terminals" not in rendered
    assert "nginx" not in rendered
    assert "./ops/scripts/verify.sh containers" in rendered


def test_health_check_is_advisory(rendered_verify: str) -> None:
    """It exits 0 unless run with ``--strict`` or given an argument it does not have."""
    assert rendered_verify.rstrip().endswith("exit 0")
    assert not re.search(r"^set -e", rendered_verify, re.MULTILINE)
    assert _nonzero_exits(rendered_verify) == [
        ("*)", "exit 2"),
        ('elif [ "$STRICT" -eq 1 ]; then', "exit 1"),
    ]


# ── Security: no secret reaches a file or a remote command line ──────────────


def test_pipeline_never_assembles_env_production(rendered_ci: str, remote_script: str) -> None:
    """CI writes no secrets file of its own.

    The legacy pipeline built ``.env.users`` from a heredoc of masked CI
    variables and COPYed the result into the runtime image. Nothing here may
    do that again: the only thing that produces the file is the deploy host,
    running ``osprey users env`` against its own ``.env``.

    The file is therefore *named* exactly once, as that command's destination
    on the host, and nowhere else — no CI-side assembly, no artifact, no COPY.
    """
    assert "ENVEOF" not in rendered_ci
    assert "cat > .env.users" not in rendered_ci

    mentions = [line.strip() for line in rendered_ci.splitlines() if ".env.users" in line]
    assert mentions == ["osprey users env --output .env.users"]
    assert mentions[0] in remote_script


def test_the_host_render_never_streams_secrets_to_the_job_log(remote_script: str) -> None:
    """``users env`` must write to a file, not to stdout.

    Without ``--output`` the command echoes the assembled subset — every
    credential the deployment runs on — and in this job stdout is the CI log,
    which is retained, searchable, and visible to everyone with read access to
    the project. The flag is also what creates the file at mode 0600 from its
    first byte; a shell redirect would leave it world-readable on the host.

    Pinned as a positive assertion rather than as the absence of a redirect:
    dropping the flag is a one-token edit whose damage is invisible until a
    real pipeline runs with real secrets in it.
    """
    render_lines = [
        line.strip()
        for line in remote_script.splitlines()
        if "users env" in line and "osprey" in line
    ]
    assert len(render_lines) == 1, render_lines
    assert "--output .env.users" in render_lines[0]
    assert ">" not in render_lines[0]

    # The written file must be the one `osprey up` then reads: both resolve it
    # against the repo root they are run in, so the render has to happen in the
    # same directory — any other destination deploys a stack whose containers
    # have no environment.
    assert "osprey up -d" in remote_script


def test_registry_token_is_never_written_to_a_file(
    rendered_ci: str, exemplar_deploy: DeployConfig
) -> None:
    """The registry credential is passed to ``docker login`` and nowhere else."""
    token = exemplar_deploy.registry.token_env_var
    uses = [line.strip() for line in rendered_ci.splitlines() if f"${token}" in line]
    assert uses == [f'- docker login -u "$CI_REGISTRY_USER" -p "${token}" "$REGISTRY_HOST"']


def test_no_secret_is_expanded_into_the_remote_command_line(
    remote_script: str, exemplar: dict[str, Any]
) -> None:
    """Nothing the profile declares as a secret crosses the SSH boundary.

    The heredoc is unquoted, so a ``$NAME`` here would be expanded by the
    runner and land in the deploy host's process arguments — visible to every
    user on the box. The host reads its own repo-root ``.env`` instead.
    """
    declared = exemplar["env"]["required"]
    # A profile that declared nothing would pass this loop without checking
    # anything, and the exemplar's list is small enough for that to happen by
    # accident on an edit.
    assert declared, "the exemplar declares no secrets, so this test proves nothing"
    for name in declared:
        assert f"${name}" not in remote_script


def test_native_service_tokens_are_absent(rendered_ci: str) -> None:
    """Tokens the framework mints per deployment never appear in CI.

    The event dispatcher's bearer token and its sidecar counterpart are minted
    on the deploy host and belong to the running stack, not to the pipeline.
    """
    assert "EVENT_DISPATCHER" not in rendered_ci
    assert "event_dispatcher" not in rendered_ci
    assert "sidecar_token" not in rendered_ci


def test_ssh_key_is_ci_only_and_lands_outside_the_project(rendered_ci: str) -> None:
    """The deploy key authenticates the job; it is not deployment environment."""
    assert '- cp "$DEPLOY_SSH_KEY" ~/.ssh/id_ed25519 && chmod 600 ~/.ssh/id_ed25519' in (
        rendered_ci
    )
    assert "DEPLOY_SSH_KEY" not in yaml.safe_load(rendered_ci)["variables"]


def test_the_exemplar_facility_recipe_pulls_its_base_through_the_base_registry() -> None:
    """The facility recipe follows the rule every shipped recipe follows."""
    from tests.deployment.test_service_dockerfiles import _base_registry_violations

    recipe = EXEMPLAR_DIR / "ops" / "services" / "facility-mcp" / "Dockerfile"
    assert _base_registry_violations(recipe.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("base_registry", ["", "mirror.example.org/dockerhub"])
def test_the_exemplar_facility_fragment_hands_its_recipe_the_site_args(
    base_registry: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``osprey up`` builds the facility recipe from the registry the site declares.

    The fragment renders the site build args into its ``build`` block, and
    renders no ``args:`` at all when the deployment declares none.
    """
    from osprey.deployment.compose_generator import (
        SITE_IMAGE_AXES,
        _site_image_args_for_context,
        render_template,
    )

    for name in SITE_IMAGE_AXES:
        monkeypatch.delenv(name, raising=False)
    source = EXEMPLAR_DIR / "ops" / "services" / "facility-mcp"
    services = tmp_path / "services"
    (services / "facility-mcp").mkdir(parents=True)
    shared = Path(osprey.__file__).parent / "templates" / "services" / "_site_image_args.j2"
    (services / "_site_image_args.j2").write_text(shared.read_text(encoding="utf-8"))
    template = services / "facility-mcp" / "docker-compose.yml.j2"
    template.write_text((source / "docker-compose.yml.j2").read_text(encoding="utf-8"))
    context = tmp_path / "out"
    context.mkdir()
    (context / "Dockerfile").write_text((source / "Dockerfile").read_text(encoding="utf-8"))
    config: dict[str, Any] = {
        "project_name": "demo",
        "services": {},
        "deployment": {},
        "system": {"timezone": "UTC"},
    }
    if base_registry:
        config["images"] = {"base_registry": base_registry}
    config["site_image_build_args"] = _site_image_args_for_context(config, str(context))
    monkeypatch.chdir(tmp_path)

    rendered = render_template("services/facility-mcp/docker-compose.yml.j2", config, str(context))

    text = Path(rendered).read_text(encoding="utf-8")
    build = yaml.safe_load(text)["services"]["facility-mcp"]["build"]
    if base_registry:
        assert build["args"] == {"OSPREY_BASE_REGISTRY": base_registry}
    else:
        assert "args" not in build
        assert "args:" not in text


# ── A deployment that declares engine packages ───────────────────────────────
#
# The machine tree's `simulation/engines.yaml` turns the render job into one
# that builds the virtual accelerator's engine image: `osprey build` runs the
# declared engines inside that image, so the job needs a docker daemon. In
# registry mode the images stage then pushes the image under the tag the
# render recorded.


def _declaring_dir(tmp_path: Path, *, machine: str | None = None) -> Path:
    """A copy of the exemplar whose machine tree declares an engine package."""
    from osprey_facility.engine_packages import DECLARATION_FILE

    profile_dir = tmp_path / "demo-facility"
    shutil.copytree(EXEMPLAR_DIR, profile_dir)
    root = profile_dir / (machine or "facility")
    (root / DECLARATION_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / DECLARATION_FILE).write_text("packages:\n  - pyat==0.6.1\n", encoding="utf-8")
    return profile_dir


def _local_profile(exemplar: dict[str, Any]) -> tuple[dict[str, Any], DeployConfig]:
    """The exemplar without a registry: the host builds its own images."""
    profile = copy.deepcopy(exemplar)
    del profile["deploy"]["registry"]
    deploy = parse_deploy_block(profile)
    assert deploy is not None
    return profile, deploy


@pytest.fixture
def declaring_ci(exemplar: dict[str, Any], exemplar_deploy: DeployConfig, tmp_path: Path) -> str:
    """The pipeline a declaring registry deployment renders."""
    return render_ci(exemplar, exemplar_deploy, profile_dir=_declaring_dir(tmp_path))


def _jobs(rendered: str) -> dict[str, Any]:
    return {k: v for k, v in yaml.safe_load(rendered).items() if isinstance(v, dict)}


def _script(job: dict[str, Any], key: str = "script") -> str:
    return "\n".join(job.get(key, []))


def test_the_declaration_is_read_off_the_machine_tree(
    exemplar: dict[str, Any], exemplar_deploy: DeployConfig, tmp_path: Path
) -> None:
    """``declares_engines`` follows the declaration file, nothing else."""
    assert not build_ci_context(exemplar, exemplar_deploy, EXEMPLAR_DIR, REPO_NAME).declares_engines
    context = build_ci_context(exemplar, exemplar_deploy, _declaring_dir(tmp_path), REPO_NAME)
    assert context.declares_engines
    assert context.has_images_stage


def test_a_named_machine_root_is_where_the_declaration_lives(
    exemplar: dict[str, Any], exemplar_deploy: DeployConfig, tmp_path: Path
) -> None:
    """With ``machine:`` the machine repo, checked out with the project, declares."""
    profile = copy.deepcopy(exemplar)
    profile["machine"] = "machine"
    profile_dir = _declaring_dir(tmp_path, machine="machine")
    context = build_ci_context(profile, exemplar_deploy, profile_dir, REPO_NAME)
    assert context.declares_engines
    render_build = _jobs(render(CI_TEMPLATES["gitlab"], context))["render-build"]
    # A machine repository is a submodule of the deployment repo: the job must
    # check it out, or the build finds no machine root.
    assert render_build["variables"]["GIT_SUBMODULE_STRATEGY"] == "recursive"


def test_a_machine_root_outside_the_project_is_refused(
    exemplar: dict[str, Any], exemplar_deploy: DeployConfig, tmp_path: Path
) -> None:
    """The docker daemon of the job sees the project directory and nothing else."""
    from osprey_connectors.errors import BuildProfileError
    from osprey_facility.engine_packages import DECLARATION_FILE

    profile_dir = _declaring_dir(tmp_path)
    outside = tmp_path / "machine"
    (outside / DECLARATION_FILE).parent.mkdir(parents=True)
    (outside / DECLARATION_FILE).write_text("packages: []\n", encoding="utf-8")
    profile = copy.deepcopy(exemplar)
    profile["machine"] = "../machine"
    with pytest.raises(BuildProfileError, match="inside the deployment repo"):
        build_ci_context(profile, exemplar_deploy, profile_dir, REPO_NAME)


def test_a_declaring_render_job_builds_the_engine_image(declaring_ci: str) -> None:
    """The render job carries a docker client, a daemon, and the force switch."""
    job = _jobs(declaring_ci)["render-build"]
    assert job["services"] == [{"name": "docker:29-dind", "alias": "docker"}]
    variables = job["variables"]
    assert variables["DOCKER_HOST"] == "tcp://docker:2376"
    assert variables["DOCKER_TLS_CERTDIR"] == "/certs"
    assert variables["DOCKER_CERT_PATH"] == "/certs/client"
    assert variables["DOCKER_TLS_VERIFY"] == "1"
    assert variables["OSPREY_PREBUILT_IMAGES"] == "0"
    assert variables["OSPREY_FORCE_ENGINE_BUILD"] == "1"
    # The engine cutoff and the versions read off git need the whole history.
    assert variables["GIT_DEPTH"] == 0
    assert "GIT_SUBMODULE_STRATEGY" not in variables
    # The registry build cache is what the images job reuses the layers from.
    assert variables["OSPREY_BUILD_CACHE_TO"] == (
        "type=registry,ref=$REGISTRY/osprey-build-cache:{key},mode=max"
    )
    before = _script(job, "before_script")
    # The job's Python is the images' own; the docker client is installed onto
    # it at a pinned version, with the buildx plugin the cache flags need.
    assert job["image"].startswith("python:")
    assert "download.docker.com/linux/static/stable/$(uname -m)/docker-29." in before
    assert "docker/buildx/releases/download/v" in before
    assert (
        'docker login -u "$CI_REGISTRY_USER" -p "$DEMO_REGISTRY_TOKEN" "$REGISTRY_HOST"' in before
    )
    assert _script(job) == "osprey validate\nosprey build --skip-lifecycle --skip-deps"


def test_a_declaring_registry_pipeline_pushes_the_recorded_engine_image(
    declaring_ci: str,
) -> None:
    """The images stage builds the rendered VA context and pushes the identity's tag.

    The tag is read from the render's ``engine-packages.json`` when the job
    runs — the build wrote the identity's tag there — never a literal the
    scaffolder wrote.
    """
    jobs = _jobs(declaring_ci)
    job = jobs["image:virtual_accelerator"]
    assert job["stage"] == "images"
    assert job["image"] == "docker:29"
    assert job["services"] == [{"name": "docker:29-dind", "alias": "docker"}]
    assert job["needs"] == ["render-build"]
    script = _script(job)
    assert "build/engine-packages.json" in script
    assert "build/services/virtual_accelerator/docker-compose.yml" in script
    assert (
        "--cache-from type=registry,ref=$REGISTRY/osprey-build-cache:virtual_accelerator" in script
    )
    assert 'docker push "$VA_IMAGE"' in script
    build = next(line for line in script.splitlines() if line.startswith("docker build"))
    assert '-t "$VA_IMAGE"' in build
    assert build.endswith("build/services/virtual_accelerator")
    # No scaffold-time image name: the VA's tag exists only in the record.
    assert "-va:" not in declaring_ci
    # The deploy job pulls that tag, so it waits for the push.
    assert jobs["deploy"]["needs"] == ["render-build", "image:virtual_accelerator"]


def test_the_push_tag_and_build_args_are_the_ones_the_render_recorded(
    declaring_ci: str, tmp_path: Path
) -> None:
    """Run the job's own extraction lines against a render, through a fake docker."""
    import subprocess
    import sys

    record = {"image": "registry.example.org/accelerator/demo-facility-va:abc123"}
    render_dir = tmp_path / "work"
    context = render_dir / "build" / "services" / "virtual_accelerator"
    context.mkdir(parents=True)
    (render_dir / "build" / "engine-packages.json").write_text(json.dumps(record))
    compose = {
        "services": {
            "virtual-accelerator": {
                "build": {
                    "context": "./build/services/virtual_accelerator",
                    "args": {"OSPREY_VERSION": "2026.12.0", "PIP_INDEX": "https://x/y z"},
                }
            }
        }
    }
    (context / "docker-compose.yml").write_text(yaml.safe_dump(compose))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(
        '#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done >> "$DOCKER_LOG"\n'
        'printf -- "--\\n" >> "$DOCKER_LOG"\n'
    )
    (bin_dir / "docker").chmod(0o755)
    # The job's python3 is one with PyYAML, as the job's `apk add` gives it.
    (bin_dir / "python3").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (bin_dir / "python3").chmod(0o755)

    script = _script(_jobs(declaring_ci)["image:virtual_accelerator"])
    log = tmp_path / "docker.log"
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "DOCKER_LOG": str(log),
        "REGISTRY": "registry.example.org/accelerator/demo-facility",
    }
    subprocess.run(["sh", "-ec", script], cwd=render_dir, env=env, check=True)

    build, push, _ = log.read_text().split("--\n")
    build_argv = build.splitlines()
    assert build_argv[0] == "build"
    assert build_argv[build_argv.index("-t") + 1] == record["image"]
    assert "--build-arg=OSPREY_VERSION=2026.12.0" in build_argv
    assert "--build-arg=PIP_INDEX=https://x/y z" in build_argv
    assert build_argv[-1] == "build/services/virtual_accelerator"
    assert push.splitlines() == ["push", record["image"]]

    # A fragment that does not name the service fails the job before any build.
    (context / "docker-compose.yml").write_text("services: {}\n")
    log.unlink()
    failed = subprocess.run(["sh", "-ec", script], cwd=render_dir, env=env, check=False)
    assert failed.returncode != 0
    assert not log.exists()


def test_a_declaring_local_pipeline_builds_on_the_host(
    exemplar: dict[str, Any], tmp_path: Path
) -> None:
    """Without a registry the render job still builds the image; nothing is pushed."""
    profile, deploy = _local_profile(exemplar)
    rendered = render_ci(profile, deploy, profile_dir=_declaring_dir(tmp_path))
    jobs = _jobs(rendered)
    render_build = jobs["render-build"]
    assert render_build["services"] == [{"name": "docker:29-dind", "alias": "docker"}]
    assert render_build["variables"]["OSPREY_FORCE_ENGINE_BUILD"] == "1"
    assert "OSPREY_BUILD_CACHE_TO" not in render_build["variables"]
    assert "docker login" not in _script(render_build, "before_script")
    assert "image:virtual_accelerator" not in jobs
    assert "images" not in yaml.safe_load(rendered)["stages"]
    assert jobs["deploy"]["needs"] == ["render-build"]


def test_without_a_declaration_the_render_job_is_runtime_free(rendered_ci: str) -> None:
    """No daemon, no docker client, no force switch: the job only renders."""
    job = _jobs(rendered_ci)["render-build"]
    assert "services" not in job
    assert "variables" not in job
    assert "OSPREY_FORCE_ENGINE_BUILD" not in rendered_ci
    assert "engine-packages" not in rendered_ci
    assert _jobs(rendered_ci)["deploy"]["needs"] == ["render-build"]
