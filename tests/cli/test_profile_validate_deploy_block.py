"""The ``deploy:`` block schema, as ``osprey profile validate`` enforces it.

The block carries the coordinates a pipeline consumes — CI platform, registry,
deploy host, image source, external projects — and nothing the profile already
answers. Keys that belong elsewhere are rejected *by name* rather than ignored,
so a facility transcribing its deployment learns where each fact actually goes
instead of shipping a deployment silently missing it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from osprey.cli.build_profile_deploy import (
    IMAGE_SOURCES,
    SUPPORTED_CI_PLATFORMS,
    parse_deploy_block,
)
from osprey.cli.build_profile_load import _KNOWN_PROFILE_KEYS, load_profile
from osprey.cli.profile_cmd import profile
from osprey.upgrade.stamp import current_deployment_format, write_deployment_stamp
from osprey_connectors.errors import BuildProfileError, ConfigurationError

VALID_DEPLOY: dict[str, Any] = {
    "ci": "gitlab",
    "registry": {
        "url": "git.example.org:5050/physics/production/facility-profiles",
        "token_env_var": "FACILITY_REGISTRY_TOKEN",
    },
    "host": {
        "name": "appsdev2",
        "fqdn": "appsdev2.example.org",
        "user": "operator",
        "project_path": "/home/operator/projects/facility-profiles",
    },
}


def _deploy(**overrides: Any) -> dict[str, Any]:
    """A valid deploy block with *overrides* applied at the top level."""
    block = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in VALID_DEPLOY.items()
    }
    for key, value in overrides.items():
        if value is None:
            block.pop(key, None)
        else:
            block[key] = value
    return block


def _write_profile(tmp_path: Path, deploy: Any) -> Path:
    body: dict[str, Any] = {"name": "Facility", "extends": "hello-world"}
    if deploy is not None:
        body["deploy"] = deploy
    # ``data:`` is required of a repo profile and must resolve to a real
    # directory, so the tree is part of writing a valid profile.
    path = tmp_path / "profile.yml"
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    write_deployment_stamp(tmp_path, current_deployment_format())
    return path


def _refusal(deploy: Any) -> str:
    """The accumulated problem report for an invalid block."""
    with pytest.raises(BuildProfileError) as excinfo:
        parse_deploy_block({"name": "Facility", "deploy": deploy})
    return str(excinfo.value)


# ---------------------------------------------------------------------------
# The key is part of the schema, and the block is optional
# ---------------------------------------------------------------------------


def test_deploy_is_a_known_profile_key() -> None:
    assert "deploy" in _KNOWN_PROFILE_KEYS


def test_a_profile_without_a_deploy_block_parses_to_none(tmp_path: Path) -> None:
    """Deployment coordinates are opt-in — a laptop-only profile needs none."""
    assert load_profile(_write_profile(tmp_path, None)).deploy is None


def test_a_valid_block_parses_into_typed_coordinates(tmp_path: Path) -> None:
    deploy = load_profile(_write_profile(tmp_path, VALID_DEPLOY)).deploy

    assert deploy is not None
    assert deploy.ci == "gitlab"
    assert deploy.image_source == "registry"
    assert deploy.registry is not None
    assert deploy.registry.url == "git.example.org:5050/physics/production/facility-profiles"
    assert deploy.registry.token_env_var == "FACILITY_REGISTRY_TOKEN"
    assert deploy.host.name == "appsdev2"
    assert deploy.host.fqdn == "appsdev2.example.org"
    assert deploy.host.user == "operator"
    assert deploy.host.project_path == "/home/operator/projects/facility-profiles"
    assert deploy.external_projects == []


def test_the_block_must_be_a_mapping() -> None:
    assert "must be a mapping" in _refusal(["gitlab"])


def test_every_refusal_is_a_configuration_error() -> None:
    """`BuildProfileError` subclasses it — the CLI's error handling depends on
    that, and so does every caller that catches the broader class."""
    with pytest.raises(ConfigurationError):
        parse_deploy_block({"deploy": {}})


_BEAM_VIEWER = {
    "name": "beam-viewer",
    "url": "git.example.org:5050/physics/beam-viewer",
    "image": "beam-viewer:latest",
}


@pytest.mark.parametrize(
    ("overrides", "fragments"),
    [
        # ci -- the platform name, and only platforms with a template
        pytest.param({"ci": None}, ("'ci' is required", "'gitlab'"), id="ci-missing"),
        pytest.param(
            {"ci": "jenkins"},
            ("'jenkins'", "no pipeline template", *map(repr, SUPPORTED_CI_PLATFORMS)),
            id="ci-unsupported-names-the-supported",
        ),
        # `ci:` names the platform, not a mapping of pipeline coordinates: everything
        # else comes from the CI environment at run time.
        pytest.param(
            {"ci": {"provider": "gitlab", "project_id": 951}},
            ("names the platform as a string", "not a mapping"),
            id="ci-legacy-mapping",
        ),
        # A `gitlab:` block is not a deploy key: the platform is named through `ci:`.
        pytest.param(
            {"gitlab": {"host": "git.example.org", "project_id": 951}},
            ("'gitlab' is not a deploy key", 'ci: "gitlab"'),
            id="removed-gitlab-block",
        ),
        # image_source and registry
        pytest.param(
            {"registry": None},
            ("'registry' is required when image_source is 'registry'",),
            id="registry-missing-when-images-are-pulled",
        ),
        pytest.param(
            {"image_source": "rsync"},
            ("'rsync'", *map(repr, IMAGE_SOURCES)),
            id="image-source-unknown-names-the-valid",
        ),
        pytest.param(
            {"registry": {"url": ""}}, ("'registry.url' is required",), id="registry-url-empty"
        ),
        # An image reference built from a scheme-prefixed URL is unpullable, and the
        # failure would otherwise surface only on the deploy host.
        pytest.param(
            {"registry": {"url": "https://git.example.org:5050/physics"}},
            ("'registry.url' must not include a scheme",),
            id="registry-url-with-a-scheme",
        ),
        pytest.param(
            {"registry": {"url": "git.example.org:5050/p", "provider": "gitlab"}},
            ("'registry' has unknown key(s): 'provider'",),
            id="registry-unknown-subkey",
        ),
        pytest.param(
            {
                "registry": {
                    **VALID_DEPLOY["registry"],
                    "token_env_var": "FACILITY_REGISTRY_TOKEN\n",
                }
            },
            ("must be an environment variable NAME", "not starting with a digit"),
            id="token-env-var-trailing-newline",
        ),
        # The block references variable names; a value here would land a secret in a
        # version-controlled file.
        pytest.param(
            {
                "registry": {
                    **VALID_DEPLOY["registry"],
                    "token_env_var": "glpat-XxYyZz123",  # gitleaks:allow — refused by the schema
                }
            },
            ("must be an environment variable NAME",),
            id="token-value-where-a-name-belongs",
        ),
        # host -- where the deployment actually runs
        pytest.param({"host": None}, ("'host' is required",), id="host-missing"),
        # It is resolved on the deploy host, where nobody's working directory is
        # knowable from here.
        pytest.param(
            {"host": {**VALID_DEPLOY["host"], "project_path": "projects/facility-profiles"}},
            ("'host.project_path' must be absolute",),
            id="host-project-path-relative",
        ),
        pytest.param(
            {"host": {**VALID_DEPLOY["host"], "port": 22}},
            ("'host' has unknown key(s): 'port'",),
            id="host-unknown-subkey",
        ),
        # external_projects
        pytest.param(
            {"external_projects": [{"name": "beam-viewer"}]},
            (
                "'external_projects[0].url' is required",
                "'external_projects[0].image' is required",
            ),
            id="external-project-without-url-and-image",
        ),
        pytest.param(
            {"external_projects": [_BEAM_VIEWER, dict(_BEAM_VIEWER)]},
            ("repeats 'beam-viewer'",),
            id="external-projects-sharing-a-name",
        ),
        pytest.param(
            {"external_projects": {"beam-viewer": {}}},
            ("'external_projects' must be a list",),
            id="external-projects-not-a-list",
        ),
        pytest.param(
            {"registries": {"url": "git.example.org:5050/p"}},
            ("unknown key 'registries'", "did you mean 'registry'?"),
            id="unknown-key-names-its-closest-spelling",
        ),
    ],
)
def test_an_invalid_block_is_refused_naming_the_problem(
    overrides: dict[str, Any], fragments: tuple[str, ...]
) -> None:
    message = _refusal(_deploy(**overrides))

    for fragment in fragments:
        assert fragment in message


# ---------------------------------------------------------------------------
# ci — the platform name, and only platforms with a template
# ---------------------------------------------------------------------------


def test_gitlab_is_the_only_platform_with_a_template_today() -> None:
    """Pinned so adding a platform to the tuple is a deliberate act that has to
    come with the template the scaffolding verbs look up by this name."""
    assert SUPPORTED_CI_PLATFORMS == ("gitlab",)


# ---------------------------------------------------------------------------
# image_source and registry
# ---------------------------------------------------------------------------


def test_image_source_defaults_to_pulling_what_ci_built() -> None:
    parsed = parse_deploy_block({"deploy": _deploy()})

    assert parsed is not None
    assert parsed.image_source == "registry"


def test_image_source_local_needs_no_registry() -> None:
    """A host that builds its own images has nothing to pull from."""
    parsed = parse_deploy_block({"deploy": _deploy(image_source="local", registry=None)})

    assert parsed is not None
    assert parsed.registry is None


# ---------------------------------------------------------------------------
# host — where the deployment actually runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing", ["name", "user", "project_path"])
def test_each_host_coordinate_is_required(missing: str) -> None:
    host = {key: value for key, value in VALID_DEPLOY["host"].items() if key != missing}

    assert f"'host.{missing}' is required" in _refusal(_deploy(host=host))


def test_host_fqdn_is_optional() -> None:
    host = {key: value for key, value in VALID_DEPLOY["host"].items() if key != "fqdn"}
    parsed = parse_deploy_block({"deploy": _deploy(host=host)})

    assert parsed is not None
    assert parsed.host.fqdn is None


# ---------------------------------------------------------------------------
# external_projects
# ---------------------------------------------------------------------------


def test_external_projects_parse_into_typed_entries() -> None:
    parsed = parse_deploy_block(
        {
            "deploy": _deploy(
                external_projects=[
                    {
                        "name": "beam-viewer",
                        "url": "git.example.org:5050/physics/beam-viewer",
                        "image": "beam-viewer:latest",
                        "token_env_var": "BEAM_VIEWER_DEPLOY_TOKEN",
                    }
                ]
            )
        }
    )

    assert parsed is not None
    assert [entry.name for entry in parsed.external_projects] == ["beam-viewer"]
    assert parsed.external_projects[0].token_env_var == "BEAM_VIEWER_DEPLOY_TOKEN"


# ---------------------------------------------------------------------------
# Keys the profile owns are rejected by name, not ignored
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "value", "expected_home"),
    [
        ("llm", {"provider": "anthropic"}, "`provider:` and `model:`"),
        ("timezone", "America/Los_Angeles", "system.timezone"),
        ("control_system", {"type": "epics"}, "control_system.type"),
        ("users", ["operator"], "modules.web_terminals.users"),
        ("ci_image_prefix", "mirror.example.org/dockerhub", "images.base_registry"),
    ],
)
def test_a_profile_owned_key_is_rejected_naming_its_real_home(
    key: str, value: Any, expected_home: str
) -> None:
    message = _refusal(_deploy(**{key: value}))

    assert f"'{key}' is not a deploy key" in message
    assert expected_home in message


@pytest.mark.parametrize("key", ["env", "environment"])
def test_the_deploy_block_declares_no_environment_variables(key: str) -> None:
    """It names them (`registry.token_env_var`); the profile's own
    `env.required` / `env.defaults` is the one channel that declares them."""
    message = _refusal(_deploy(**{key: {"required": ["FACILITY_REGISTRY_TOKEN"]}}))

    assert f"'{key}' is not a deploy key" in message
    assert "`env.required` / `env.defaults`" in message


# ---------------------------------------------------------------------------
# The commented stub an emitted profile carries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["demo", "hello-world"])
def test_an_emitted_profile_offers_the_deploy_block_as_a_comment_only(preset: str) -> None:
    """Guards the emitter's double-emit foot-gun: a commented template that
    also lands as an active key would give the profile two ``deploy:`` homes,
    the second silently winning. It must appear exactly once, commented."""
    from osprey.cli.build_profile_emit import emit_standalone_profile_yaml

    text = emit_standalone_profile_yaml(preset, (), "Emitted", project_name="emitted")

    assert "deploy" not in (yaml.safe_load(text) or {})
    assert [line for line in text.splitlines() if line.strip() == "# deploy:"] == ["# deploy:"]
    assert "deploy:" not in [line.strip() for line in text.splitlines()]


def test_the_emitted_stub_is_a_block_the_schema_accepts() -> None:
    """A template that documents a shape the validator refuses would teach the
    facility the wrong one, and it would only find out after uncommenting."""
    from osprey.cli.build_profile_emit import emit_standalone_profile_yaml

    text = emit_standalone_profile_yaml("demo", (), "Emitted", project_name="emitted")
    lines = text.splitlines()
    start = lines.index("# deploy:")
    stub = []
    for line in lines[start:]:
        if not line.startswith("#"):
            break
        stub.append(line[2:] if line.startswith("# ") else line[1:])
    block = yaml.safe_load("\n".join(stub))

    assert parse_deploy_block(block) is not None


# ---------------------------------------------------------------------------
# Every problem in the block is reported at once
# ---------------------------------------------------------------------------


def test_the_refusal_reports_every_problem_at_once() -> None:
    """A facility filling this in for the first time is transcribing a handful
    of coordinates; one round-trip per mistake is the slowest way to learn it."""
    message = _refusal({"ci": "jenkins", "llm": {"provider": "anthropic"}})

    assert "'jenkins'" in message
    assert "'llm' is not a deploy key" in message
    assert "'registry' is required" in message
    assert "'host' is required" in message
    assert message.count("\n  - ") == 4


# ---------------------------------------------------------------------------
# `osprey profile validate` is where a facility meets all of this
# ---------------------------------------------------------------------------


def test_validate_accepts_a_profile_carrying_a_deploy_block(
    runner: CliRunner, tmp_path: Path
) -> None:
    result = runner.invoke(profile, ["validate", str(_write_profile(tmp_path, VALID_DEPLOY))])

    assert result.exit_code == 0, result.output


def test_validate_reports_the_deploy_target(runner: CliRunner, tmp_path: Path) -> None:
    """ "Valid" alone cannot say whether the coordinates were read at all."""
    result = runner.invoke(profile, ["validate", str(_write_profile(tmp_path, VALID_DEPLOY))])

    assert "gitlab CI" in result.output
    assert "operator@appsdev2" in result.output


def test_validate_says_nothing_about_deploy_when_the_block_is_absent(
    runner: CliRunner, tmp_path: Path
) -> None:
    result = runner.invoke(profile, ["validate", str(_write_profile(tmp_path, None))])

    assert result.exit_code == 0, result.output
    assert "Deploy" not in result.output


def test_validate_exits_nonzero_and_names_the_problem(runner: CliRunner, tmp_path: Path) -> None:
    path = _write_profile(tmp_path, _deploy(ci="jenkins"))
    result = runner.invoke(profile, ["validate", str(path)])

    assert result.exit_code != 0
    assert "jenkins" in result.output
