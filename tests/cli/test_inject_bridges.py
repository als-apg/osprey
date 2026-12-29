"""Tests for the ``_inject_<bridge>`` build steps in ``osprey.cli.build_cmd``.

The four chat bridges (Nextcloud Talk, Google Chat, Slack, Teams) are
independent injectors with one contract, so this file pins it once,
parametrized over ``BRIDGES``. Each injector copies the bundled
``templates/services/<bridge>/`` compose template, writes the
``services.<bridge>`` config + registers it in ``deployed_services``
(additively and idempotently), and — the part a config-level assertion cannot
reach — writes a config block that is *sufficient to render the template*. The
compose template reads ``services.<bridge>.trigger`` with no ``| default``, so a
missing key would render an empty ``DISPATCH_TRIGGER`` and produce a bridge that
either crash-loops or fires a trigger nobody declared. The render tests
therefore assert on the rendered compose text, not merely on a zero exit code.

What genuinely differs per bridge is a field of :class:`Bridge`; what only one
bridge has is a test of its own, naming that bridge.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment, FileSystemLoader
from ruamel.yaml import YAML

from osprey.bridges.core import CoreConfig
from osprey.bridges.slack.config import SlackBridgeConfig
from osprey.cli.build_cmd import (
    _inject_gchat_bridge,
    _inject_nextcloud_bridge,
    _inject_slack_bridge,
    _inject_teams_bridge,
)
from osprey.cli.build_injectors import _refresh_service_dir
from osprey.cli.build_profile import (
    GChatBridgeProfileConfig,
    NextcloudBridgeProfileConfig,
    SlackBridgeProfileConfig,
    TeamsBridgeProfileConfig,
)
from osprey.deployment.compose_generator import _inject_project_metadata
from tests.cli._lifecycle_build import invoke_build


@dataclass(frozen=True)
class Bridge:
    """One chat bridge, and everything about it the shared tests cannot derive."""

    #: The profile key, which is also the ``services.<key>`` name.
    key: str
    config_cls: type
    inject: Callable[..., None]
    default_trigger: str
    #: The package the container runs.
    module: str
    #: What the operator supplies by hand.
    credentials: tuple[str, ...]
    #: Optional settings beyond the ones every bridge passes through.
    optional_settings: tuple[str, ...] = ()
    #: Service keys written beside ``path``, ``trigger`` and ``mentions``.
    extra_service_keys: dict[str, object] = field(default_factory=dict)
    #: Volumes mounted ahead of the state volume.
    extra_volumes: tuple[str, ...] = ()
    #: Files shipped beside the compose template and its image context.
    extra_files: tuple[str, ...] = ()

    @property
    def container(self) -> str:
        """The compose service name."""
        return self.key.replace("_", "-")

    @property
    def env_prefix(self) -> str:
        """The prefix of the bridge's own environment variables."""
        return self.key.removesuffix("bridge").upper()

    @property
    def service_block(self) -> dict[str, object]:
        """The whole ``services.<key>`` block a default profile block writes.

        No pinned image: the template's own ``| default`` supplies the local
        build tag, matching the sibling injectors.
        """
        return {
            "path": f"./services/{self.key}",
            "trigger": self.default_trigger,
            "mentions": True,
            **self.extra_service_keys,
        }


NEXTCLOUD = Bridge(
    key="nextcloud_bridge",
    config_cls=NextcloudBridgeProfileConfig,
    inject=_inject_nextcloud_bridge,
    default_trigger="nextcloud-question",
    module="osprey.bridges.nextcloud_talk",
    credentials=(
        "NEXTCLOUD_BASE_URL",
        "NEXTCLOUD_BOT_ACCOUNT",
        "NEXTCLOUD_APP_PASSWORD",
        "NEXTCLOUD_ROOMS",
    ),
)
GCHAT = Bridge(
    key="gchat_bridge",
    config_cls=GChatBridgeProfileConfig,
    inject=_inject_gchat_bridge,
    default_trigger="gchat-question",
    module="osprey.bridges.google_chat",
    credentials=("GCHAT_SA_KEY", "GCHAT_SUBSCRIPTION", "GCHAT_APP_ID"),
    optional_settings=("APP_VERSION_DISPLAY",),
    extra_service_keys={"progress_card": True},
    # The read-only SA key, mounted at the SAME host path it carries in the
    # container so GCHAT_SA_KEY names one file on both sides. The `:-/dev/null`
    # sentinel is what keeps an unset key a boot-time abort (named by
    # require_startup) rather than a compose-level "empty spec ::ro" error that
    # never mentions the variable. The other bridges' secrets are variables, not
    # files, so they mount nothing here.
    extra_volumes=("${GCHAT_SA_KEY:-/dev/null}:${GCHAT_SA_KEY:-/dev/null}:ro",),
)
SLACK = Bridge(
    key="slack_bridge",
    config_cls=SlackBridgeProfileConfig,
    inject=_inject_slack_bridge,
    default_trigger="slack-question",
    module="osprey.bridges.slack",
    credentials=("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN"),
    optional_settings=("APP_VERSION_DISPLAY",),
)
TEAMS = Bridge(
    key="teams_bridge",
    config_cls=TeamsBridgeProfileConfig,
    inject=_inject_teams_bridge,
    default_trigger="teams-question",
    module="osprey.bridges.teams",
    credentials=(
        "TEAMS_APP_ID",
        "TEAMS_APP_SECRET",
        "TEAMS_TENANT_ID",
        "TEAMS_SERVICEBUS_CONNECTION_STRING",
        "TEAMS_SERVICEBUS_QUEUE",
    ),
    optional_settings=(
        "APP_VERSION_DISPLAY",
        "TEAMS_CLOUD",
        "TEAMS_FILES_DRIVE_ID",
        "TEAMS_FILES_FOLDER",
    ),
    extra_files=("relay/function_app.py",),
)

BRIDGES = [NEXTCLOUD, GCHAT, SLACK, TEAMS]

#: Declares every bridge's default trigger, plus one that is nobody's default.
_TRIGGERS_YAML = """\
dispatcher:
  dispatch_target: http://dispatch-worker-1:10011
triggers:
""" + "".join(
    f"  - name: {name}\n    source: webhook\n    action:\n      prompt: Answer the question.\n"
    for name in [*(b.default_trigger for b in BRIDGES), "other-trigger"]
)

_PROFILE_YAML = """\
extends: hello-world
name: BridgeTest
project_name: chatproj
provider: anthropic
model: claude-haiku-4-5
"""

_DISPATCH_YAML = "dispatch:\n  triggers: triggers.yml\n"

#: ``${NAME}`` / ``${NAME:-default}`` / ``${NAME:?message}``.
_COMPOSE_VAR_RE = re.compile(r"^\$\{(?P<name>[A-Z0-9_]+)(?::-(?P<default>[^}]*))?(?::\?[^}]*)?\}$")

_PACKAGED_SERVICES = (
    Path(__file__).resolve().parents[2] / "src" / "osprey" / "templates" / "services"
)


@pytest.fixture(params=BRIDGES, ids=[b.key.removesuffix("_bridge") for b in BRIDGES])
def bridge(request: pytest.FixtureRequest) -> Bridge:
    """The bridge under test; every test that takes it runs once per bridge."""
    return request.param


def _write_project(tmp_path: Path, **overrides: object) -> Path:
    """A project dir with a minimal config.yml and a pre-existing deployed service."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    config = {
        "project_name": "fixture",
        "deployed_services": ["postgresql"],
        "services": {"postgresql": {}},
        "system": {"timezone": "UTC"},
        **overrides,
    }
    YAML().dump(config, project_path / "config.yml")
    return project_path


def _read_config(project_path: Path) -> dict:
    """Reload config.yml as a plain dict."""
    return yaml.safe_load((project_path / "config.yml").read_text(encoding="utf-8"))


def _render_compose(project_path: Path, bridge: Bridge) -> str:
    """Render the project's copy of the bridge compose template.

    Mirrors ``compose_generator.render_template``'s production context exactly:
    the project's own ``config.yml`` passed through ``_inject_project_metadata``
    (which is what supplies ``osprey_labels``/``osprey_version``/
    ``osprey_env_present``). Rendering the *project's* copy rather than the
    packaged template is deliberate — it is the copy ``osprey up``
    renders, so this is the artifact the injector is responsible for.
    """
    env = Environment(loader=FileSystemLoader(str(project_path)))
    template = env.get_template(f"services/{bridge.key}/docker-compose.yml.j2")
    return template.render(**_inject_project_metadata(_read_config(project_path)))


def _rendered_service(project_path: Path, bridge: Bridge) -> dict:
    """The bridge's own service block out of the rendered compose file."""
    return yaml.safe_load(_render_compose(project_path, bridge))["services"][bridge.container]


def _walk_scalars(node: object, path: str = "") -> list[tuple[str, object]]:
    """Flatten a parsed-YAML subtree to ``(dotted-path, scalar)`` pairs."""
    if isinstance(node, dict):
        return [p for k, v in node.items() for p in _walk_scalars(v, f"{path}.{k}")]
    if isinstance(node, list):
        return [p for i, v in enumerate(node) for p in _walk_scalars(v, f"{path}[{i}]")]
    return [(path, node)]


def _build_project(
    tmp_path: Path, bridge_yaml: str, *, dispatch_yaml: str = _DISPATCH_YAML
) -> tuple[Path, object]:
    """Run a full ``osprey build`` from a profile carrying ``bridge_yaml``.

    Returns the built project path (which may not exist, for the failure cases)
    and the click result.
    """
    repo_dir = tmp_path / "chatproj"
    (repo_dir / "data").mkdir(parents=True)
    (repo_dir / "triggers.yml").write_text(_TRIGGERS_YAML, encoding="utf-8")
    (repo_dir / "profile.yml").write_text(
        f"{_PROFILE_YAML}{dispatch_yaml}{bridge_yaml}", encoding="utf-8"
    )
    result = invoke_build(repo_dir)
    return repo_dir / "build", result


def _resolve_compose_env(
    environment: dict[str, object], host_env: dict[str, str] | None = None
) -> dict[str, str]:
    """Resolve each ``${VAR...}`` entry the way compose would against ``host_env``."""
    host_env = host_env or {}
    resolved: dict[str, str] = {}
    for key, raw in environment.items():
        value = str(raw)
        match = _COMPOSE_VAR_RE.match(value)
        if match is None:
            resolved[key] = value
            continue
        name = match.group("name")
        if host_env.get(name):
            resolved[key] = host_env[name]
        elif match.group("default") is not None:
            resolved[key] = match.group("default")
        else:
            resolved[key] = ""
    return resolved


# ── injector unit behavior ───────────────────────────────────────────────────


def test_inject_bridge_copies_template_dir(tmp_path: Path, bridge: Bridge) -> None:
    """The bundled compose template dir is copied into services/<bridge>."""
    project_path = _write_project(tmp_path)

    bridge.inject(bridge.config_cls(), project_path=project_path)

    dest = project_path / "services" / bridge.key
    for name in (
        "docker-compose.yml.j2",
        "Dockerfile",
        ".dockerignore",
        ".osprey-layer-anchor",
        *bridge.extra_files,
    ):
        assert (dest / name).is_file(), name


def test_inject_bridge_writes_service_config(tmp_path: Path, bridge: Bridge) -> None:
    """The service block is written whole, and deployed_services is additive —
    keeps existing services, appends the bridge."""
    project_path = _write_project(tmp_path)

    bridge.inject(bridge.config_cls(), project_path=project_path)

    config = _read_config(project_path)
    assert config["services"][bridge.key] == bridge.service_block
    assert config["deployed_services"] == ["postgresql", bridge.key]


def test_inject_bridge_writes_mentions_off(tmp_path: Path, bridge: Bridge) -> None:
    """``mentions: false`` in the profile reaches the service config and the render."""
    project_path = _write_project(tmp_path)

    bridge.inject(bridge.config_cls(mentions=False), project_path=project_path)

    assert _read_config(project_path)["services"][bridge.key]["mentions"] is False
    env = _rendered_service(project_path, bridge)["environment"]
    assert env[f"{bridge.env_prefix}MENTIONS"] == "false"


def test_inject_gchat_bridge_writes_progress_card_off(tmp_path: Path) -> None:
    """``progress_card: false`` in the profile reaches the service config."""
    project_path = _write_project(tmp_path)

    _inject_gchat_bridge(GChatBridgeProfileConfig(progress_card=False), project_path=project_path)

    assert _read_config(project_path)["services"]["gchat_bridge"]["progress_card"] is False


def test_inject_bridge_writes_custom_trigger(tmp_path: Path, bridge: Bridge) -> None:
    """A non-default profile trigger reaches the service config verbatim."""
    project_path = _write_project(tmp_path)

    bridge.inject(bridge.config_cls(trigger="other-trigger"), project_path=project_path)

    assert _read_config(project_path)["services"][bridge.key]["trigger"] == "other-trigger"


def test_inject_bridge_deployed_services_idempotent(tmp_path: Path, bridge: Bridge) -> None:
    """Re-running the injector does not duplicate the deployed_services entry."""
    project_path = _write_project(tmp_path)

    bridge.inject(bridge.config_cls(), project_path=project_path)
    bridge.inject(bridge.config_cls(), project_path=project_path)

    config = _read_config(project_path)
    assert config["deployed_services"].count(bridge.key) == 1
    # And the second run left one well-formed service block, not a merged mess.
    assert config["services"][bridge.key] == bridge.service_block


def test_inject_bridge_missing_config_yml_is_noop(tmp_path: Path, bridge: Bridge) -> None:
    """Missing config.yml is a warned no-op (mirrors _inject_bluesky), not a crash."""
    project_path = tmp_path / "project"
    project_path.mkdir()
    # No config.yml written.

    bridge.inject(bridge.config_cls(), project_path=project_path)

    assert not (project_path / "config.yml").exists()
    # Template is still copied before the config.yml check.
    assert (project_path / "services" / bridge.key / "Dockerfile").is_file()


def test_inject_bridge_ships_the_partials_its_template_imports(
    tmp_path: Path, bridge: Bridge
) -> None:
    """The injector lands the shared macro files the compose template imports.

    The template imports them by paths relative to the PROJECT root, which is
    where the deploy-time renderer's loader is rooted. A project that received
    the template but not the partials therefore renders nothing at all:
    ``osprey up`` fails with ``TemplateNotFound``, one deploy too late. The
    injector runs alone here, with no build behind it, because that is exactly
    the path on which the partials would otherwise never arrive.
    """
    project_path = _write_project(tmp_path)

    bridge.inject(bridge.config_cls(), project_path=project_path)

    for partial in ("_network_axis.j2", "_env_axis.j2", "_site_image_args.j2"):
        assert (project_path / "services" / partial).is_file(), (
            f"the compose template's own import target {partial} must travel with it"
        )


def test_inject_bridge_skips_user_owned_service(tmp_path: Path, bridge: Bridge) -> None:
    """A `scaffold claim services/<bridge>` leaves the project copy untouched.

    The claim is the operator's edit surface for the compose file, so the
    injector must not refresh it back to the packaged version. Config
    registration still runs — the claim covers the template, not the service's
    presence in `deployed_services`.
    """
    project_path = _write_project(tmp_path, scaffold={"user_owned": [f"services/{bridge.key}"]})
    dest = project_path / "services" / bridge.key
    dest.mkdir(parents=True)
    (dest / "docker-compose.yml.j2").write_text("# operator's own\n", encoding="utf-8")

    bridge.inject(bridge.config_cls(), project_path=project_path)

    assert (dest / "docker-compose.yml.j2").read_text(encoding="utf-8") == "# operator's own\n"
    assert not (dest / "Dockerfile").exists()
    assert bridge.key in _read_config(project_path)["deployed_services"]


def test_inject_bridge_renders_without_dispatch_pair_deployed(
    tmp_path: Path, bridge: Bridge
) -> None:
    """The config block alone renders a valid compose for an EXTERNAL dispatcher.

    With neither event_dispatcher nor dispatch_worker in deployed_services the
    template takes its `else` branches: no `depends_on` (compose errors on a
    depends_on naming an undefined service) and passthrough URLs. This is the
    render path that proves the injector supplies every variable the template
    needs on its own, without help from _inject_dispatch.
    """
    project_path = _write_project(tmp_path)

    bridge.inject(bridge.config_cls(), project_path=project_path)

    rendered = _render_compose(project_path, bridge)
    assert "{{" not in rendered and "{%" not in rendered
    svc = yaml.safe_load(rendered)["services"][bridge.container]
    assert "depends_on" not in svc
    env = svc["environment"]
    # Both URLs must be REQUIRED-variable references (`${VAR:?...}`). Compose
    # renders an unset *bare* `${VAR}` as an empty string rather than an absent
    # key, so CoreConfig.from_env's default would never fire: the stack would
    # boot and then fail every dispatch against a protocol-less URL — and where
    # a failed event is left unsettled (an unacknowledged Pub/Sub or queue
    # message, an unadvanced Talk offset) the same event would come back again
    # and again. The `:?` guard is what makes that a startup failure instead.
    #
    # Asserted as "names the var and carries a :? guard" rather than by string
    # equality on purpose: the guard's PRESENCE is the contract, the operator
    # message after `:?` is free wording. Do not tighten this back into an
    # equality check against the current message — that couples the test to
    # prose and breaks on every rewording.
    for var in ("DISPATCHER_URL", "WORKER_URL"):
        value = env[var]
        assert value.startswith(f"${{{var}"), f"{var} must reference its own env var: {value!r}"
        assert ":?" in value, f"{var} must fail closed when unset (no :? guard): {value!r}"
    assert env["DISPATCH_TRIGGER"] == bridge.default_trigger


# ── one bridge only: Slack ───────────────────────────────────────────────────


def test_slack_bridge_layer_anchor_is_byte_identical_to_every_other_context() -> None:
    """The anchor file is the same bytes as every other service context's.

    BuildKit shares the framework deps layer across service images only when
    every instruction up to it — and every file those instructions COPY — is
    identical. A drifted anchor quietly rebuilds the whole framework install
    for this one image.
    """
    ours = (_PACKAGED_SERVICES / "slack_bridge" / ".osprey-layer-anchor").read_bytes()
    assert ours == (_PACKAGED_SERVICES / "nextcloud_bridge" / ".osprey-layer-anchor").read_bytes()
    assert ours == (_PACKAGED_SERVICES / "teams_bridge" / ".osprey-layer-anchor").read_bytes()


def test_slack_bridge_dockerfile_is_the_no_extra_bridge_recipe() -> None:
    """The Dockerfile follows the no-extra bridge precedent (nextcloud) below its header.

    The Slack bridge needs only the framework's core dependencies, so the image
    carries no extras layer: everything from ``FROM`` down is the Nextcloud
    bridge's recipe, instruction for instruction.
    """

    def body(name: str) -> str:
        text = (_PACKAGED_SERVICES / name / "Dockerfile").read_text(encoding="utf-8")
        return text[text.index("FROM ") :]

    assert body("slack_bridge") == body("nextcloud_bridge")
    header = (_PACKAGED_SERVICES / "slack_bridge" / "Dockerfile").read_text(encoding="utf-8")
    assert "OSPREY_SLACK_BRIDGE_IMAGE" in header
    assert "CMD" not in header


def test_inject_slack_bridge_carries_operator_authored_keys(tmp_path: Path) -> None:
    """An author-written axis on the service block (an env passthrough) survives
    the injector's whole-block replacement and reaches the render."""
    project_path = _write_project(
        tmp_path, services={"slack_bridge": {"env": ["SITE_EGRESS_HINT"]}}
    )

    _inject_slack_bridge(SlackBridgeProfileConfig(), project_path=project_path)

    svc = _read_config(project_path)["services"]["slack_bridge"]
    assert svc["env"] == ["SITE_EGRESS_HINT"]
    assert svc["trigger"] == "slack-question"
    env = _rendered_service(project_path, SLACK)["environment"]
    assert env["SITE_EGRESS_HINT"] == "${SITE_EGRESS_HINT}"


def test_slack_bridge_foreign_image_is_run_as_named_never_built(tmp_path: Path) -> None:
    """An image other than the OSPREY-built tag is pulled and run, never built."""
    project_path = _write_project(tmp_path)
    _inject_slack_bridge(SlackBridgeProfileConfig(), project_path=project_path)

    config = _read_config(project_path)
    config["services"]["slack_bridge"]["image"] = "registry.example/slack:1"
    YAML().dump(config, project_path / "config.yml")

    rendered = _rendered_service(project_path, SLACK)
    assert "build" not in rendered
    assert rendered["image"] == "${OSPREY_SLACK_BRIDGE_IMAGE:-registry.example/slack:1}"


def test_slack_bridge_state_paths_match_their_code_defaults(tmp_path: Path) -> None:
    """``DEDUP_PATH``'s compose default equals the config dataclass's default.

    Its reader is a plain ``e.get(NAME, default)``, for which "" is an accepted
    value, so the compose file restates the code default as a literal ``:-``
    fallback. The default is read back OUT of the real config class rather
    than restated here, so changing either side alone fails. The inbox lives
    beside it (``default_inbox_dir``), so it lands on the same volume.
    """
    project_path = _write_project(tmp_path)
    _inject_slack_bridge(SlackBridgeProfileConfig(), project_path=project_path)

    svc = _rendered_service(project_path, SLACK)
    environment = svc["environment"]
    code_default = CoreConfig.from_env({}).dedup_path

    match = _COMPOSE_VAR_RE.match(str(environment["DEDUP_PATH"]))
    assert match is not None and match.group("default") == code_default
    assert _resolve_compose_env(environment)["DEDUP_PATH"] == code_default
    # The state root the default sits under is the named volume's mount point.
    assert code_default.startswith("/data/")
    assert "slack_bridge_data:/data" in svc["volumes"]
    overridden = _resolve_compose_env(environment, host_env={"DEDUP_PATH": "/srv/x.json"})
    assert overridden["DEDUP_PATH"] == "/srv/x.json"


def test_slack_bridge_rendered_env_boots_the_real_config(tmp_path: Path) -> None:
    """The rendered environment, with the operator's .env supplied, satisfies the
    bridge's own startup check — and without the tokens it names both."""
    project_path = _write_project(tmp_path)
    _inject_slack_bridge(SlackBridgeProfileConfig(), project_path=project_path)

    environment = _rendered_service(project_path, SLACK)["environment"]
    host_env = {
        "SLACK_BOT_TOKEN": "xoxb-test",
        "SLACK_APP_TOKEN": "xapp-test",
        "EVENT_DISPATCHER_TOKEN": "d",
        "DISPATCH_WORKER_TOKEN": "w",
        "DISPATCHER_URL": "http://dispatcher:1",
        "WORKER_URL": "http://worker:2",
    }
    cfg = SlackBridgeConfig.from_env(_resolve_compose_env(environment, host_env))
    cfg.require_startup()
    assert cfg.bot_token == "xoxb-test"
    assert cfg.app_token == "xapp-test"
    assert cfg.mentions is True
    assert cfg.core.trigger == "slack-question"

    no_tokens = {k: v for k, v in host_env.items() if not k.startswith("SLACK_")}
    bare = SlackBridgeConfig.from_env(_resolve_compose_env(environment, no_tokens))
    with pytest.raises(ValueError, match="SLACK_BOT_TOKEN, SLACK_APP_TOKEN"):
        bare.require_startup()


# ── one bridge only: Teams ───────────────────────────────────────────────────


def test_inject_teams_bridge_copies_the_relay_source_beside_the_template(tmp_path: Path) -> None:
    """The nested relay directory travels with the template, file for file.

    Every other bundled service template is flat, so this is the one copy whose
    recursion matters. The relay is what fills the Service Bus queue the bridge
    drains: an operator publishes it to Azure Functions *out of the deployment
    repo*, which is the only reason its source is in a compose template
    directory at all. A copy that flattened or skipped it would leave a bridge
    that comes up healthy and never receives a message.
    """
    project_path = _write_project(tmp_path)

    _inject_teams_bridge(TeamsBridgeProfileConfig(), project_path=project_path)

    relay = project_path / "services" / "teams_bridge" / "relay"
    for name in ("function_app.py", "validation.py", "host.json", "requirements.txt"):
        assert (relay / name).is_file(), f"the relay's {name} did not reach the project"


def test_inject_teams_bridge_leaves_byte_compiled_residue_behind(tmp_path: Path) -> None:
    """A ``__pycache__`` in the packaged template never reaches a project.

    The relay source is importable Python that the framework's own tests load by
    path, so in a source checkout the packaged template directory grows a
    ``__pycache__/`` as a side effect of running them. The recursive copy must
    not stamp one developer's byte-compiled artifacts into every project built
    from that checkout — they are machine- and interpreter-specific, and nothing
    in the deployment repo should carry an untracked build artifact whose origin
    the operator cannot explain.

    Exercised through :func:`_refresh_service_dir` on a synthetic template so
    the proof does not depend on whether this particular checkout happens to
    have run the relay tests yet.
    """
    src_dir = tmp_path / "packaged"
    (src_dir / "relay" / "__pycache__").mkdir(parents=True)
    (src_dir / "docker-compose.yml.j2").write_text("# template\n", encoding="utf-8")
    (src_dir / "relay" / "validation.py").write_text("x = 1\n", encoding="utf-8")
    (src_dir / "relay" / "__pycache__" / "validation.pyc").write_bytes(b"\x00")

    dest_dir = tmp_path / "project" / "services" / "teams_bridge"
    dest_dir.parent.mkdir(parents=True)

    assert _refresh_service_dir(src_dir, dest_dir, "teams_bridge", set()) is True

    assert (dest_dir / "relay" / "validation.py").is_file()
    assert not list(dest_dir.rglob("__pycache__")), "byte-compiled residue reached the project"


# ── full `osprey build` ──────────────────────────────────────────────────────


def test_full_build_with_bridge_renders_service_dir(tmp_path: Path, bridge: Bridge) -> None:
    """A full build from a bridge-declaring profile scaffolds the service dir and
    registers the bridge in the project's config.yml."""
    project_path, result = _build_project(tmp_path, f"{bridge.key}: {{}}\n")

    assert result.exit_code == 0, result.output

    dest = project_path / "services" / bridge.key
    for name in ("docker-compose.yml.j2", "Dockerfile", *bridge.extra_files):
        assert (dest / name).is_file(), name

    config = _read_config(project_path)
    assert config["services"][bridge.key] == bridge.service_block
    # The bridge is injected after the dispatch pair, so the pair the template
    # gates on is already registered by the time the bridge's block is written.
    assert {bridge.key, "event_dispatcher", "dispatch_worker"} <= set(config["deployed_services"])


def test_full_build_compose_renders_with_no_unrendered_jinja(
    tmp_path: Path, bridge: Bridge
) -> None:
    """The built project's bridge compose renders clean: no leftover Jinja, and
    every template-substituted value is non-empty.

    This is the assertion that actually guards the injector's contract with the
    template. A variable the injector forgot to supply does not fail the build —
    it renders an empty value (or, for `services.<bridge>`, an undefined
    attribute error at deploy time), so exit code 0 proves nothing on its own.
    """
    project_path, result = _build_project(tmp_path, f"{bridge.key}: {{}}\n")
    assert result.exit_code == 0, result.output

    rendered = _render_compose(project_path, bridge)

    assert "{{" not in rendered, f"unrendered Jinja expression in compose:\n{rendered}"
    assert "{%" not in rendered, f"unrendered Jinja statement in compose:\n{rendered}"

    doc = yaml.safe_load(rendered)
    svc = doc["services"][bridge.container]
    # A Jinja variable the injector failed to supply resolves to Undefined, which
    # renders as the empty string — `TZ: ` parses back as None, `DISPATCH_TRIGGER:
    # ""` as "". Neither is ever legitimate inside this service block, so walking
    # it for empty scalars catches a dropped variable that the render itself
    # swallows. (Scoped to the service: the top-level `volumes:`/`networks:`
    # declarations are valueless by design.)
    for path, value in _walk_scalars(svc):
        # OSPREY_VERSION is the one legitimately-empty value: the template
        # defaults it to '' for installs where the version cannot be resolved.
        if path.endswith("OSPREY_VERSION"):
            continue
        assert value not in (None, ""), f"empty rendered value at {path}"
    # Image falls back to the per-project local build tag (no pinned image).
    image_var = f"OSPREY_{bridge.key.upper()}_IMAGE"
    assert svc["image"] == f"${{{image_var}:-chatproj-{bridge.container}:local}}"
    assert svc["container_name"] == f"chatproj-{bridge.container}"
    assert svc["build"]["context"] == f"./build/services/{bridge.key}"
    assert svc["build"]["args"]["OSPREY_PROJECT_NAME"] == "chatproj"
    assert svc["command"] == ["python", "-m", bridge.module]
    assert svc["depends_on"] == {"event-dispatcher": {"condition": "service_healthy"}}
    env = svc["environment"]
    # The one variable with no template-side default.
    assert env["DISPATCH_TRIGGER"] == bridge.default_trigger
    assert env[f"{bridge.env_prefix}MENTIONS"] == "true"
    # deployed_services carries the dispatch pair, so both URLs are resolved
    # in-network from the injected ports. This branch deliberately gets NO `${...:?}`
    # required-variable guard (unlike the external-dispatcher branch): there is no
    # host env var to demand, so a guard here would break a co-deployed stack that
    # correctly sets nothing.
    assert env["DISPATCHER_URL"] == "http://event-dispatcher:10010"
    assert env["WORKER_URL"] == "http://dispatch-worker-1:10011"
    # Credentials stay BARE — deliberately, and for a different reason than the
    # URLs above. A bare `${VAR}` is not fail-closed at the compose layer (unset
    # renders an empty string, not an absent key); these fail closed one layer up,
    # in the bridge's require_startup(), whose falsy check treats "" as missing and
    # aborts naming every missing var at once — a better operator message than
    # compose's per-variable `:?`. What must never appear here is a `:-` default,
    # which would boot the bridge authenticating as nobody, against a guessable
    # host, or draining some other project's queue. Do not "harmonise" these with
    # the `:?` form above without moving the require_startup contract too.
    # The dispatch tokens are bare for the same reason, and `osprey up` mints them.
    for var in (*bridge.credentials, "EVENT_DISPATCHER_TOKEN", "DISPATCH_WORKER_TOKEN"):
        assert env[var] == f"${{{var}}}"
    # The optional settings are the opposite case: unset is the normal reading,
    # so they carry an empty `:-` fallback rather than a bare reference that
    # would warn on every ordinary deploy, and the bridge's config class owns
    # their defaults.
    for var in (
        "BRIDGE_TRUST_ENV",
        "POLL_INTERVAL",
        "HISTORY_ANSWER_LIMIT",
        *bridge.optional_settings,
    ):
        assert env[var] == f"${{{var}:-}}"
    assert env["OSPREY_SPOOL_DIR"].endswith(f"/{bridge.container}")
    assert env["OSPREY_STATE_DIR"].endswith(f"/{bridge.container}")
    assert env["TZ"] == "UTC"
    # No leftovers from the sibling template it was copied from.
    siblings = tuple(b.env_prefix for b in BRIDGES if b is not bridge)
    assert not [k for k in env if k.startswith(siblings)]
    # Every bridge reaches out to its chat service and opens no listening
    # socket: no published ports, and no healthcheck to probe one with.
    assert "ports" not in svc
    assert "healthcheck" not in svc
    # The state volume. Beside it, the bridge's own spool (its agent-record
    # entries) and its own per-container state directory, both bind-mounted
    # under its identity.
    assert sorted(svc["volumes"]) == sorted(
        [
            *bridge.extra_volumes,
            f"{bridge.key}_data:/data",
            f"./var/spool/{bridge.container}:/app/var/spool/{bridge.container}",
            f"./var/state/{bridge.container}:/app/var/state/{bridge.container}",
        ]
    )
    assert f"{bridge.key}_data" in doc["volumes"]


def test_full_build_custom_trigger_reaches_rendered_compose(tmp_path: Path, bridge: Bridge) -> None:
    """A profile-declared trigger flows profile → config.yml → DISPATCH_TRIGGER."""
    project_path, result = _build_project(tmp_path, f"{bridge.key}:\n  trigger: other-trigger\n")
    assert result.exit_code == 0, result.output

    env = _rendered_service(project_path, bridge)["environment"]
    assert env["DISPATCH_TRIGGER"] == "other-trigger"


def test_full_build_without_bridge_scaffolds_no_bridge_service(tmp_path: Path) -> None:
    """Every block is opt-in: a profile with none of them deploys no bridge."""
    project_path, result = _build_project(tmp_path, "")
    assert result.exit_code == 0, result.output

    config = _read_config(project_path)
    for bridge in BRIDGES:
        assert bridge.key not in config["deployed_services"]
        assert bridge.key not in config.get("services", {})
        assert not (project_path / "services" / bridge.key).exists()


def test_full_build_all_four_bridges_coexist(tmp_path: Path) -> None:
    """Declaring every chat bridge deploys all four, each with its own trigger.

    The channels are independent injectors writing disjoint config keys, so a
    project may answer on all of them at once. Guards against a copy-paste slip
    in one injector clobbering another's service block — the likeliest defect in
    a family of near-identical functions.
    """
    project_path, result = _build_project(tmp_path, "".join(f"{b.key}: {{}}\n" for b in BRIDGES))
    assert result.exit_code == 0, result.output

    config = _read_config(project_path)
    for bridge in BRIDGES:
        assert config["services"][bridge.key]["trigger"] == bridge.default_trigger
        assert bridge.key in config["deployed_services"]
        assert (project_path / "services" / bridge.key / "Dockerfile").is_file()


# ── validation failures surface through the build ────────────────────────────


def _build_errors(caplog: pytest.LogCaptureFixture) -> str:
    """The build's logged error text, unwrapped.

    ``result.output`` carries rich's ANSI codes and terminal-width line wrapping,
    so substring assertions against it are width-dependent; the log records hold
    the raw message (the idiom ``test_build_preset`` uses for its warning
    assertions).
    """
    return " ".join(r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR)


def test_full_build_bridge_without_dispatch_block_aborts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bridge: Bridge
) -> None:
    """A bridge declared with no dispatch: block aborts the build with the fix named.

    The check itself lives in BuildProfile.validate; this asserts the
    BuildProfileError it raises actually reaches an operator running
    `osprey build`, rather than being swallowed into a bare non-zero exit.
    """
    with caplog.at_level(logging.ERROR):
        project_path, result = _build_project(tmp_path, f"{bridge.key}: {{}}\n", dispatch_yaml="")

    assert result.exit_code != 0
    errors = _build_errors(caplog)
    assert "Build profile validation failed" in errors
    assert f"{bridge.key} requires a 'dispatch:' block" in errors
    assert not (project_path / "services" / bridge.key).exists()


def test_full_build_unknown_trigger_aborts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, bridge: Bridge
) -> None:
    """A trigger absent from the resolved triggers file aborts the build, listing
    the names that ARE declared."""
    with caplog.at_level(logging.ERROR):
        project_path, result = _build_project(tmp_path, f"{bridge.key}:\n  trigger: ghost\n")

    assert result.exit_code != 0
    errors = _build_errors(caplog)
    assert "Build profile validation failed" in errors
    assert f"{bridge.key}.trigger 'ghost' is not declared in" in errors
    # The declared alternatives are named so the operator can fix it in one pass.
    assert bridge.default_trigger in errors
    assert not (project_path / "services" / bridge.key).exists()
