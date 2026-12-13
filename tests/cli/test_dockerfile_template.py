"""Tests for the generated reference Dockerfile and .dockerignore.

`osprey build` renders a reference container recipe (Dockerfile +
.dockerignore) into every project root. These tests pin:

- content invariants (base image, port, project path, the site-extension
  ARG contract),
- the security-critical .dockerignore entries (secrets never enter the image),
- the pairing between the repo's hatch exclude list and its .gitignore (what
  must not ship has to be kept out of both),
- that a Claude Code regeneration never touches the Dockerfile (it is
  rendered by `osprey build` and owned by the user in between), and
- the anti-drift guard: every `osprey <cmd>` invocation inside the rendered
  Dockerfile must resolve against the real click command tree, so renaming
  or removing a CLI command/flag fails these tests instead of silently
  shipping a broken recipe.
"""

import fnmatch
import json
import pathlib
import re
import shlex
import subprocess
import tomllib

import click
import pytest
from click.testing import CliRunner

from osprey.cli.main import cli
from osprey.cli.templates.scaffolding import _default_image_facts
from osprey.deployment.image_facts import IMAGE_PYTHON
from osprey.deployment.members import WORKSPACE_MEMBERS
from osprey.port_layout import DEFAULT_PORT_BASE, default_port, layout_ports
from osprey.utils.workspace import PRE_UPGRADE_AUDIT_RELPATH
from tests._builds import BuiltProject
from tests.deployment._cache_mounts import assert_build_caches_mounted
from tests.deployment._dockerfile_frontend import builtin_frontend_problems
from tests.deployment._pip_probe import (
    APT_NOOP,
    UV_TO_PIP,
    deps_sandbox,
    primer_pip_argv,
    probe_wheel_body,
    run_body,
    stubbed_env,
)
from tests.deployment._proxy_idiom import assert_apt_runs_carry_proxy_idiom

# The site-extension contract: exactly these quoted build ARGs, with these
# defaults. (CLAUDE_CLI_VERSION is rendered without quotes and is not captured.)
EXPECTED_ARGS = {
    "OSPREY_PIP_SPEC": "osprey-framework",
    "OSPREY_DEV": "",
    "OSPREY_PIP_PRE": "",
    "PIP_NO_PROXY": "",
    "PIP_INDEX_URL": "",
    "PIP_EXTRA_INDEX_URL": "",
    "OSPREY_OFFLINE": "0",
    "OSPREY_SITE_CA": "",
    "OSPREY_BASE_REGISTRY": "docker.io",
    "PLAYWRIGHT_DOWNLOAD_HOST": "",
    "OSPREY_SKIP_BROWSER": "",
}


def _render(repo: pathlib.Path, preset: str, *set_pairs: str) -> pathlib.Path:
    """Materialize a deployment repo from *preset* and render its build/ zone.

    Returns the render — ``<repo>/build`` — because that is where the Dockerfile
    lands: it is derived output like everything else the build produces.
    """
    args = ["init", str(repo), "--preset", preset, "--no-git"]
    for pair in set_pairs:
        args += ["--set", pair]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output

    result = CliRunner().invoke(
        cli, ["build", "--repo", str(repo), "--skip-deps", "--skip-lifecycle"]
    )
    assert result.exit_code == 0, result.output
    return repo / "build"


@pytest.fixture(scope="module")
def hello_project(tmp_path_factory):
    """Render a hello-world deployment once, for the content checks."""
    return _render(tmp_path_factory.mktemp("dockerfile-tpl") / "hello-docker", "hello-world")


@pytest.fixture(scope="module")
def deps_project(tmp_path_factory):
    """The same, for a deployment whose profile declares pip dependencies."""
    return _render(
        tmp_path_factory.mktemp("dockerfile-deps") / "deps-docker",
        "hello-world",
        "dependencies=[numpy, pydantic>=2]",
    )


@pytest.fixture(scope="module")
def packages_project(tmp_path_factory):
    """The same, for a deployment whose profile declares ``environment.packages``."""
    return _render(
        tmp_path_factory.mktemp("dockerfile-packages") / "packages-docker",
        "hello-world",
        'environment.packages=["pyepics"]',
    )


class TestDockerfileContent:
    """Content invariants of the rendered Dockerfile."""

    @pytest.mark.parametrize("project", ["hello_project", "deps_project", "packages_project"])
    def test_rendered_recipe_needs_only_the_builtin_frontend(self, project, request):
        """Every directive, flag, mount and form a rendered recipe uses is in the
        builtin Dockerfile frontend of the Docker Engine floor
        (``RUNTIME_FLOORS[RuntimeProduct.DOCKER_ENGINE]``), so no frontend image
        is pulled from a registry ``OSPREY_BASE_REGISTRY`` cannot move."""
        text = (request.getfixturevalue(project) / "Dockerfile").read_text()
        assert builtin_frontend_problems(text) == []

    def test_rendered_at_project_root(self, hello_project):
        assert (hello_project / "Dockerfile").exists()
        assert (hello_project / ".dockerignore").exists()

    def test_base_image_port_and_project_path(self, hello_project):
        text = (hello_project / "Dockerfile").read_text()
        assert "FROM ${OSPREY_BASE_REGISTRY}/library/python:3.12-slim" in text
        # The exposed port is the layout's `web` slot at the deployment's base,
        # not a literal — moving `deployment.port_base` moves this line.
        assert f"EXPOSE {default_port('web', base=DEFAULT_PORT_BASE)}" in text
        assert "/app/hello-docker/" in text
        assert "WORKDIR /app/hello-docker" in text

    def test_the_base_python_is_the_one_the_wheels_are_judged_against(self, hello_project):
        """One constant: the FROM and the deployment-wheel fit check cannot disagree."""
        text = (hello_project / "Dockerfile").read_text()
        assert (
            f"\nFROM ${{OSPREY_BASE_REGISTRY}}/library/python:{IMAGE_PYTHON[0]}.{IMAGE_PYTHON[1]}-slim\n"
        ) in text

    def test_arg_contract(self, hello_project):
        """Exactly the contract ARGs, with the documented defaults."""
        text = (hello_project / "Dockerfile").read_text()
        declared = dict(re.findall(r'^ARG (\w+)="([^"]*)"$', text, flags=re.MULTILINE))
        assert declared == EXPECTED_ARGS

    def test_no_unrendered_jinja(self, hello_project):
        for name in ("Dockerfile", ".dockerignore"):
            text = (hello_project / name).read_text()
            assert "{{" not in text, f"unrendered Jinja in {name}"
            assert "{%" not in text, f"unrendered Jinja in {name}"

    @classmethod
    def _tools_run_body(cls, text: str) -> str:
        """The single apt RUN that installs the agent's shell tools."""
        bodies = [b for b in cls._run_command_bodies(text) if " gosu" in b]
        assert len(bodies) == 1, f"expected exactly one tools-install RUN, got {len(bodies)}"
        return bodies[0]

    @classmethod
    def _node_run_body(cls, text: str) -> str:
        """The single RUN that recreates npm's launchers beside the copied Node."""
        bodies = [b for b in cls._run_command_bodies(text) if "npm-cli.js" in b]
        assert len(bodies) == 1, f"expected exactly one npm-launcher RUN, got {len(bodies)}"
        return bodies[0]

    def test_shell_tools_come_from_the_base_image_distro(self, hello_project):
        """The agent's shell tools are Debian packages, in one apt RUN. The list
        is this image's own (curl/git/procps are runtime tools the agent's shell
        reaches for). Node is not in it: the base's Debian release ships a Node
        below the CLI's engines floor.
        """
        tools = self._tools_run_body((hello_project / "Dockerfile").read_text())
        assert (
            "apt-get install -y --no-install-recommends curl git procps ca-certificates gosu"
            in tools
        ), tools
        assert "nodejs" not in tools and " npm" not in tools, tools

    def test_node_comes_from_the_official_node_22_image(self, hello_project):
        """Node and npm are copied out of the official Node 22 image, pulled
        through the base registry like the Python base — the CLI declares
        ``node >= 22``, and a site mirror of Docker Hub stays the only registry
        the build reaches. npm's launchers are symlinks, so they are recreated
        rather than copied.
        """
        text = (hello_project / "Dockerfile").read_text()
        assert "\nFROM ${OSPREY_BASE_REGISTRY}/library/node:22-bookworm-slim AS node\n" in text
        assert "\nCOPY --from=node /usr/local/bin/node /usr/local/bin/node\n" in text
        assert (
            "\nCOPY --from=node /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm\n"
            in text
        )
        node = self._node_run_body(text)
        assert "ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm" in node
        assert "ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx" in node
        assert "The CLI declares node >= 22" in text

    def test_no_third_party_node_apt_repo(self, hello_project):
        """No third-party apt repo, and none of the machinery one needs.

        Fetching a vendor's setup script and piping it to a shell adds a second
        package source to the image, a key to trust, and a network dependency
        that fails the build wherever that host is unreachable. Asserted over
        the whole file as an absence, because that is the shape of the
        regression: any of these tokens reappearing means the pipeline came
        back.
        """
        text = (hello_project / "Dockerfile").read_text()
        for token in ("nodesource", "gnupg", "setup_20.x", "setup_22.x", "apt-key"):
            assert token not in text, f"{token} is back in the Dockerfile — third-party Node repo"
        for body in (self._tools_run_body(text), self._node_run_body(text)):
            assert "| bash" not in body and "| sh" not in body, (
                "the node layer pipes a downloaded script into a shell"
            )

    def test_npm_survives_into_the_final_image(self, hello_project):
        """npm is a runtime dependency, not a build-time convenience.

        The agent is launched as ``npx -y @anthropic-ai/claude-code@<version>``
        (agent_runner/launcher.py), so a cleanup that treats npm as build-only
        breaks the agent at run time, not at build time. The reason is pinned
        alongside the absence of any removal of it, so a future edit has to
        confront it.
        """
        text = (hello_project / "Dockerfile").read_text()
        for body in self._run_command_bodies(text):
            assert "node_modules/npm" not in body or "rm " not in body, (
                f"a RUN removes npm from the image:\n{body}"
            )
        assert "npm is a runtime dependency, not a build-time convenience" in text

    def test_apt_runs_deliver_the_proxy_settings(self, hello_project):
        """Every apt-using RUN hands apt the proxy settings before it fetches.

        The rendered project image is the ninth recipe under the same rule as
        the eight on-disk ones in
        :mod:`tests.deployment.test_service_dockerfiles`; the idiom itself is
        spelled once, in :mod:`tests.deployment._proxy_idiom`.
        """
        assert_apt_runs_carry_proxy_idiom(
            (hello_project / "Dockerfile").read_text(), "rendered project template"
        )

    def test_installs_fetch_through_the_shared_build_caches(self, hello_project):
        """Every pip and apt install in the image mounts the shared caches.

        The rule is spelled once, in :mod:`tests.deployment._cache_mounts`, and
        applied to the service recipes too, so the project, render and service
        images building in one deploy draw on the same downloads.
        """
        assert_build_caches_mounted(
            (hello_project / "Dockerfile").read_text(), "rendered project template"
        )

    def test_cli_pin_is_its_own_layer(self, hello_project):
        """The pinned CLI install stays a separate RUN from the apt layer, so
        bumping ``CLAUDE_CLI_VERSION`` does not re-run apt."""
        text = (hello_project / "Dockerfile").read_text()
        cli_bodies = [
            b
            for b in self._run_command_bodies(text)
            if "npm install -g" in b and "@anthropic-ai/claude-code" in b
        ]
        assert len(cli_bodies) == 1, f"expected exactly one CLI-install RUN, got {len(cli_bodies)}"
        assert 'npm install -g "@anthropic-ai/claude-code@${CLAUDE_CLI_VERSION}"' in cli_bodies[0]
        assert "apt-get" not in cli_bodies[0], "the CLI pin shares a RUN with the apt install"

    def test_cli_autoupdater_is_off(self, hello_project):
        """The pinned CLI must not self-update: a successful background update
        would silently replace the pin, and a failed one (always, here — npm
        installed the CLI as root, the agent runs as ``osprey``) surfaces as a
        red "Auto-update failed" line under the prompt on every session.
        ``DISABLE_AUTOUPDATER`` is a plain ``ENV`` so it survives the launch
        paths' ``CLAUDE_CODE_*`` strip and reaches the agent."""
        text = (hello_project / "Dockerfile").read_text()
        assert re.search(r"^ENV DISABLE_AUTOUPDATER=1$", text, flags=re.MULTILINE), text

    def test_dispatcher_image_cli_autoupdater_is_off(self):
        """The event-dispatcher image pins the CLI the same way and gets the
        same switch — the service Dockerfile is static, not rendered."""
        from importlib import resources

        text = (
            resources.files("osprey")
            .joinpath("templates/services/event_dispatcher/Dockerfile")
            .read_text()
        )
        assert "npm install -g @anthropic-ai/claude-code@" in text
        assert re.search(r"^ENV DISABLE_AUTOUPDATER=1$", text, flags=re.MULTILINE), text

    def test_cli_nonessential_traffic_is_off(self, hello_project):
        """The CLI makes no calls beyond the model API: no error reports, no
        feature-flag or settings downloads. A site without internet access
        then sees no failed outbound connections from the agent."""
        text = (hello_project / "Dockerfile").read_text()
        assert re.search(
            r"^ENV CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1$", text, flags=re.MULTILINE
        ), text

    def test_dispatcher_image_cli_nonessential_traffic_is_off(self):
        """Same switch in the static event-dispatcher image."""
        from importlib import resources

        text = (
            resources.files("osprey")
            .joinpath("templates/services/event_dispatcher/Dockerfile")
            .read_text()
        )
        assert re.search(
            r"^ENV CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1$", text, flags=re.MULTILINE
        ), text

    @classmethod
    def _ca_run_body(cls, text: str) -> str:
        """The single site-CA RUN body: installs the staged CA gated on
        ``OSPREY_SITE_CA`` (a no-op when the ARG is unset)."""
        bodies = [b for b in cls._run_command_bodies(text) if "update-ca-certificates" in b]
        assert len(bodies) == 1, f"expected exactly one site-CA RUN, got {len(bodies)}"
        return bodies[0]

    @pytest.mark.parametrize(
        ("pattern", "message"),
        [
            # The site CA is staged via the guaranteed-sibling glob idiom — the
            # always-present .dockerignore keeps the COPY from failing when nothing
            # is staged.
            (
                r"^COPY \.dockerignore \*\.cr\[t\] \*\.pe\[m\] /tmp/ca-ctx/",
                "missing `COPY .dockerignore *.cr[t] *.pe[m] /tmp/ca-ctx/` CA-staging idiom",
            ),
            # The wheel is staged via ``COPY .dockerignore *.wh[l]`` — the
            # always-present .dockerignore sibling keeps the COPY from failing when no
            # wheel exists.
            (
                r"^COPY \.dockerignore \*\.wh\[l\] /tmp/ctx/",
                "missing `COPY .dockerignore *.wh[l] /tmp/ctx/` wheel-staging idiom",
            ),
        ],
        ids=["site-ca", "wheel"],
    )
    def test_copy_idiom_present(self, hello_project, pattern, message):
        text = (hello_project / "Dockerfile").read_text()
        assert re.search(pattern, text, flags=re.MULTILINE), message

    def test_site_ca_layer_precedes_the_first_network_fetch(self, hello_project):
        """``update-ca-certificates`` must run before any RUN that fetches over
        HTTPS — a CA installed after the first apt/npm/pip fetch is a CA those
        fetches never trusted."""
        text = (hello_project / "Dockerfile").read_text()
        ca = self._ca_run_body(text)
        assert '[ -n "$OSPREY_SITE_CA" ]' in ca, "CA install must be gated on OSPREY_SITE_CA"
        assert "/usr/local/share/ca-certificates/" in ca
        assert text.index("update-ca-certificates") < text.index("apt-get update"), (
            "the site-CA layer must precede the first network fetch"
        )

    def test_site_ca_envs_cover_every_tool_family(self, hello_project):
        """Node, pip, Python ssl and requests each read a different variable;
        all four must point at the merged Debian bundle, so build and runtime
        fetches alike trust a staged site CA."""
        text = (hello_project / "Dockerfile").read_text()
        for var in ("NODE_EXTRA_CA_CERTS", "PIP_CERT", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
            assert f"{var}=/etc/ssl/certs/ca-certificates.crt" in text, (
                f"{var} does not point at the system bundle"
            )

    def test_ca_run_unset_arg_is_noop_success(self, hello_project, tmp_path):
        """Empirical probe: with OSPREY_SITE_CA unset the RUN is a successful
        no-op that installs nothing and still cleans up the staged context."""
        ca = self._ca_run_body((hello_project / "Dockerfile").read_text())
        result, ctx, store = _probe_ca_body(ca, tmp_path, staged=False, arg="")
        assert result.returncode == 0, (
            f"no-CA site-CA layer must exit 0:\n{result.stdout}\n{result.stderr}"
        )
        assert not ctx.exists(), "staged context not cleaned up on the no-CA path"
        assert list(store.iterdir()) == [], "a CA was installed with the ARG unset"

    def test_ca_run_installs_the_named_file(self, hello_project, tmp_path):
        """Empirical probe: with the ARG naming a staged file, the RUN lands it
        in the trust-store directory under the fixed .crt name
        update-ca-certificates requires, then cleans up."""
        ca = self._ca_run_body((hello_project / "Dockerfile").read_text())
        result, ctx, store = _probe_ca_body(ca, tmp_path, staged=True, arg="site-ca.crt")
        assert result.returncode == 0, f"site-CA install failed:\n{result.stdout}\n{result.stderr}"
        assert (store / "osprey-site-ca.crt").exists()
        assert not ctx.exists()

    def test_ca_run_missing_staged_file_fails(self, hello_project, tmp_path):
        """Empirical probe: an ARG naming a file that was never staged must fail
        the build loudly — a silently skipped CA surfaces later as an opaque
        cert error in whichever fetch hits the proxy first."""
        ca = self._ca_run_body((hello_project / "Dockerfile").read_text())
        result, _, store = _probe_ca_body(ca, tmp_path, staged=False, arg="site-ca.crt")
        assert result.returncode != 0, (
            f"site-CA layer exited 0 despite the named file missing:\n"
            f"{result.stdout}\n{result.stderr}"
        )
        assert list(store.iterdir()) == []

    @classmethod
    def _deps_run_body(cls, text: str) -> str:
        """The single deps-layer RUN body: primes ``$OSPREY_PIP_SPEC`` with the
        C toolchain installed and purged in the same layer."""
        bodies = [
            b
            for b in cls._run_command_bodies(text)
            if "build-essential" in b and "$OSPREY_PIP_SPEC" in b
        ]
        assert len(bodies) == 1, f"expected exactly one deps RUN, got {len(bodies)}"
        return bodies[0]

    @classmethod
    def _wheel_run_body(cls, text: str) -> str:
        """The single wheel-layer RUN body: force-reinstalls osprey from a
        staged ``*.whl`` (a no-op when none is present)."""
        bodies = [b for b in cls._run_command_bodies(text) if "--force-reinstall" in b]
        assert len(bodies) == 1, f"expected exactly one wheel RUN, got {len(bodies)}"
        return bodies[0]

    def test_deps_and_wheel_are_separate_layers(self, hello_project):
        """The wheel install (force-reinstall) must not share a RUN with the
        toolchain install/purge — they are distinct cache layers now."""
        text = (hello_project / "Dockerfile").read_text()
        deps = self._deps_run_body(text)
        wheel = self._wheel_run_body(text)
        assert deps is not wheel and deps != wheel
        # The toolchain lives only in the deps layer.
        assert "build-essential" in deps
        assert "build-essential" not in wheel
        # The wheel force-reinstall lives only in the wheel layer.
        assert "--force-reinstall" in wheel
        assert "--force-reinstall" not in deps

    def test_converter_browser_is_baked_in_with_its_libraries(self, hello_project):
        """The artifact converter's Chromium ships in the image, launchable by
        the unprivileged agent: installed as root with its system libraries,
        into a shared path, between the deps layer and the dev wheel."""
        text = (hello_project / "Dockerfile").read_text()
        bodies = [b for b in self._run_command_bodies(text) if "playwright install" in b]
        assert len(bodies) == 1, f"expected exactly one browser RUN, got {len(bodies)}"
        browser = bodies[0]
        assert "--with-deps" in browser
        assert "chromium" in browser
        # Playwright's bundled node needs libatomic.so.1, which the deps
        # layer's toolchain purge autoremoves; the browser RUN restores it
        # before the driver first starts.
        assert "install -y --no-install-recommends libatomic1" in browser
        assert browser.index("libatomic1") < browser.index("playwright install")

        env = re.search(r"^ENV PLAYWRIGHT_BROWSERS_PATH=(\S+)$", text, re.MULTILINE)
        assert env, "the browser path must be shared, not root's home cache"
        assert not env.group(1).startswith(("/root", "/home"))

        assert (
            text.index("apt-get purge -y build-essential")
            < env.start()
            < text.index("playwright install")
            < text.index("--force-reinstall")
        )

    def test_the_browser_run_skips_only_the_download_when_told_to(self, hello_project, tmp_path):
        """``OSPREY_SKIP_BROWSER=1`` drops the download and keeps libatomic1.

        Without the switch the install runs once, sees the site's
        ``PLAYWRIGHT_DOWNLOAD_HOST``, and a failing install fails the layer.
        """
        text = (hello_project / "Dockerfile").read_text()
        (browser,) = [b for b in self._run_command_bodies(text) if "playwright install" in b]

        def probe(name, *, skip, host="", python_exit=0):
            root = tmp_path / name
            root.mkdir()
            apt_log = root / "apt.log"
            python_log = root / "python.log"
            apt = f'#!/bin/sh\nprintf "%s\\n" "$*" >> {shlex.quote(str(apt_log))}\nexit 0\n'
            python = (
                f'#!/bin/sh\nprintf "%s|%s\\n" "$*" "$PLAYWRIGHT_DOWNLOAD_HOST" '
                f">> {shlex.quote(str(python_log))}\nexit {python_exit}\n"
            )
            env = stubbed_env(
                root,
                {"apt-get": apt, "python": python},
                OSPREY_SKIP_BROWSER=skip,
                PLAYWRIGHT_DOWNLOAD_HOST=host,
            )
            result = run_body(browser, env)
            apt_calls = apt_log.read_text().splitlines() if apt_log.exists() else []
            python_calls = python_log.read_text().splitlines() if python_log.exists() else []
            return result, apt_calls, python_calls

        result, apt_calls, python_calls = probe("skip", skip="1")
        assert result.returncode == 0, result.stderr
        assert python_calls == []
        assert any("libatomic1" in call for call in apt_calls), apt_calls

        host = "https://mirror.example.org/pw"
        result, _, python_calls = probe("mirror", skip="", host=host)
        assert result.returncode == 0, result.stderr
        assert python_calls == [f"-m playwright install --with-deps --only-shell chromium|{host}"]

        result, _, python_calls = probe("failing", skip="", python_exit=1)
        assert result.returncode != 0
        assert len(python_calls) == 1

    def test_deps_run_primes_pip_spec_with_dev_fallback(self, hello_project):
        """The deps RUN installs ``$OSPREY_PIP_SPEC`` and carries the dev-gated
        fallback (warn + install unpinned) guarded on ``OSPREY_DEV=1``."""
        text = (hello_project / "Dockerfile").read_text()
        deps = self._deps_run_body(text)
        assert '"$OSPREY_PIP_SPEC"' in deps
        assert '[ "$OSPREY_DEV" = "1" ]' in deps, "fallback must be gated on OSPREY_DEV=1"
        assert "WARNING: pin unreleased, priming with latest" in deps
        # Fallback installs the unpinned package; non-dev path fails loudly.
        assert "uv pip install osprey-framework" in deps
        assert "exit 1" in deps

    def test_deps_run_admits_prereleases_when_the_pin_is_one(self, hello_project, tmp_path):
        """The framework's ``osprey-connectors`` floor names no pre-release,
        and plain pip never picks a pre-release for a requirement that names
        none — so under ``OSPREY_PIP_PRE=1`` the primer install carries
        ``--pre`` and the whole resolve admits pre-releases."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        argv = primer_pip_argv(
            deps,
            tmp_path,
            {"OSPREY_PIP_SPEC": "osprey-framework==2026.9.0b2", "OSPREY_PIP_PRE": "1"},
        )
        assert "--prerelease=allow" in argv, argv
        assert "osprey-framework==2026.9.0b2" in argv

    def test_deps_run_stays_strict_for_a_stable_pin(self, hello_project, tmp_path):
        """Without the flag nothing admits pre-releases: a stable pin must not
        let any transitive dependency resolve to a beta."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        argv = primer_pip_argv(
            deps, tmp_path, {"OSPREY_PIP_SPEC": "osprey-framework==2026.9.0", "OSPREY_PIP_PRE": ""}
        )
        assert "--prerelease=allow" not in argv, argv

    def test_deps_run_maps_the_bypass_list_only_when_it_is_set(self, hello_project):
        """An unset ``PIP_NO_PROXY`` leaves an inherited bypass list alone.

        The RUN opens by bridging the uppercase proxy names onto the lowercase
        ones apt reads, and the site's bypass list is layered on top of that.
        Exporting it unguarded writes an empty ``NO_PROXY``/``no_proxy`` over
        the bridge whenever the deployment declares no list — which is every
        build that did not ask for one, and the failure is an apt fetch that
        goes through a proxy the build host meant it to bypass.
        """
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        assert (
            '[ -z "$PIP_NO_PROXY" ] || export NO_PROXY="$PIP_NO_PROXY" no_proxy="$PIP_NO_PROXY"'
            in deps
        ), f"the bypass-list export is not gated on the ARG being set:\n{deps}"

    def test_wheel_run_force_reinstalls_and_checks(self, hello_project):
        """The wheel RUN reinstalls osprey from the staged wheel with
        ``--no-deps --force-reinstall`` and validates with ``pip check``."""
        text = (hello_project / "Dockerfile").read_text()
        wheel = self._wheel_run_body(text)
        assert "--no-deps --force-reinstall" in wheel
        assert "pip check" in wheel
        assert "OSPREY_DEV" not in wheel, "the wheel layer's check is not dev-guarded"
        assert "/tmp/ctx/*.whl" in wheel
        assert "rm -rf /tmp/ctx" in wheel

    def test_primer_installs_the_framework_alone(self, hello_project, deps_project):
        """The primer names the OSPREY spec and nothing else — only whitespace
        sits between the spec and the ``||`` fallback, whether or not the
        profile declares dependencies. Those install later, under the frozen
        set, so they cannot take part in the framework's own resolve."""
        for project in (hello_project, deps_project):
            deps = self._deps_run_body((project / "Dockerfile").read_text())
            assert re.search(r'"\$OSPREY_PIP_SPEC" +\|\|', deps), deps
            assert re.search(r"uv pip install osprey-framework *;", deps), deps

    def test_profile_dependencies_install_under_the_frozen_set(self, deps_project):
        """Profile pip deps appear shlex-quoted on a ``pip install`` of their
        own, constrained by the set frozen after the primer."""
        deps = self._deps_run_body((deps_project / "Dockerfile").read_text())
        assert (
            "uv pip install -c /tmp/deps-ctx/pip-constraints.txt -c /opt/osprey/constraints.txt "
            "numpy 'pydantic>=2'" in deps
        ), deps
        assert deps.count("numpy") == 1, "profile deps belong to exactly one install"

    def test_no_profile_dependencies_renders_no_constrained_install(self, hello_project):
        """hello-world has no profile dependencies, so there is nothing to
        install under the frozen set — but the set is still frozen, because
        the wheel layer reads it."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        assert "-c /opt/osprey/constraints.txt" not in deps
        assert (
            "pip freeze --exclude uv --exclude pip --exclude setuptools --exclude wheel > /opt/osprey/constraints.txt"
            in deps
        )

    def test_environment_packages_on_deps_run(self, packages_project):
        """A ``--skip-deps`` render installs the list a full build installs:
        ``environment.packages`` joins the deps RUN after ``$OSPREY_PIP_SPEC``."""
        deps = self._deps_run_body((packages_project / "Dockerfile").read_text())
        assert "pyepics" in deps.split('"$OSPREY_PIP_SPEC"', 1)[1]

    @staticmethod
    def _run_command_bodies(text: str) -> list[str]:
        """Every RUN instruction's shell body, with line-continuations joined."""
        joined = re.sub(r"\\\n", " ", text)
        return re.findall(r"^RUN (?:--\S+\s+)*(.+)$", joined, flags=re.MULTILINE)

    def test_wheel_run_propagates_install_failure(self, hello_project, tmp_path):
        """Empirical probe: a failing `pip` inside the wheel-layer RUN must fail
        the whole body — the trailing `rm -rf /tmp/ctx` cleanup must not swallow
        the exit status (`fi && rm`, never `fi; rm`). Otherwise a broken dev
        wheel would build a stale image silently."""
        wheel = self._wheel_run_body((hello_project / "Dockerfile").read_text())
        result, ctx = probe_wheel_body(wheel, tmp_path, with_wheel=True)
        assert result.returncode != 0, (
            f"wheel-layer RUN exited 0 despite pip failing:\n{result.stdout}\n{result.stderr}"
        )
        assert ctx.exists(), "cleanup ran despite the install failing"

    def test_wheel_run_no_wheel_is_noop_success(self, hello_project, tmp_path):
        """Empirical probe: with no wheel staged the RUN is a successful no-op
        (the untaken `if` exits 0) and still cleans up the staged context."""
        wheel = self._wheel_run_body((hello_project / "Dockerfile").read_text())
        result, ctx = probe_wheel_body(wheel, tmp_path, with_wheel=False)
        assert result.returncode == 0, (
            f"no-wheel wheel layer must exit 0:\n{result.stdout}\n{result.stderr}"
        )
        assert not ctx.exists(), "staged context not cleaned up on the no-wheel path"

    def test_manifest_copy_precedes_deps_run(self, hello_project):
        """The dev-staged local-requirements manifest is COPYed via the same
        guaranteed-sibling glob idiom as the wheel (never fails when absent),
        immediately before the deps RUN that installs it."""
        text = (hello_project / "Dockerfile").read_text()
        match = re.search(
            r"^COPY \.dockerignore osprey-local-requirements\.tx\[t\] "
            r"osprey-lock-constraints\.tx\[t\] /tmp/deps-ctx/$",
            text,
            flags=re.MULTILINE,
        )
        assert match, "missing the manifest COPY sibling idiom"
        deps_pos = text.index(
            'uv pip install ${OSPREY_PIP_PRE:+--prerelease=allow} "$OSPREY_PIP_SPEC"'
        )
        assert match.start() < deps_pos, "manifest COPY must precede the deps RUN"

    def test_deps_run_installs_manifest_before_toolchain_purge(self, hello_project):
        """The deps RUN conditionally installs the staged manifest AFTER the
        primer (including its dev fallback) and BEFORE the toolchain purge, so
        a native dep in the local delta still compiles; the staged context is
        removed in the same RUN's cleanup."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        install = "pip install -r /tmp/deps-ctx/osprey-local-requirements.txt"
        assert "&& if [ -f /tmp/deps-ctx/osprey-local-requirements.txt ]; then" in deps, (
            "manifest install missing or not &&-chained in the deps RUN"
        )
        assert install in deps
        # Twice: alone on the lock-driven path, after the primer on the other.
        assert deps.rindex(install) > deps.index("WARNING: pin unreleased"), (
            "manifest install must follow the primer's dev-fallback construct"
        )
        assert deps.rindex(install) < deps.index("apt-get purge -y build-essential"), (
            "manifest install must precede the toolchain purge"
        )
        assert "rm -rf /tmp/deps-ctx" in deps, "deps RUN must clean up /tmp/deps-ctx"

    def test_deps_run_propagates_manifest_install_failure(self, hello_project, tmp_path):
        """Empirical probe: with a manifest staged and its `pip install -r`
        failing, the whole deps RUN body must exit nonzero — the conditional
        and the trailing cleanup must not swallow the failure."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        result, ctx = _probe_deps_body(deps, tmp_path, with_manifest=True)
        assert result.returncode != 0, (
            f"deps RUN exited 0 despite the manifest install failing:\n"
            f"{result.stdout}\n{result.stderr}"
        )
        assert ctx.exists(), "cleanup ran despite the manifest install failing"

    def test_deps_run_no_manifest_is_success(self, hello_project, tmp_path):
        """Empirical probe: with no manifest staged the conditional is a no-op
        and the deps RUN succeeds, still cleaning up the staged context."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        result, ctx = _probe_deps_body(deps, tmp_path, with_manifest=False)
        assert result.returncode == 0, (
            f"no-manifest deps RUN must exit 0:\n{result.stdout}\n{result.stderr}"
        )
        assert not ctx.exists(), "staged context not cleaned up on the no-manifest path"

    _GIT_SPEC = "git+https://example.invalid/osprey.git@0123abc"

    @classmethod
    def _member_installs(cls, calls: list[str]) -> list[str]:
        """The pip calls that pre-install a workspace member from a git spec."""
        return [c for c in calls if "#subdirectory=packages/" in c]

    @staticmethod
    def _install_calls(log) -> list[str]:
        """The logged install calls, less the layer's own uv bootstrap."""
        return [
            c
            for c in log.read_text().splitlines()
            if c.startswith("install ") and not c.startswith("install uv==")
        ]

    def test_git_spec_preinstalls_every_workspace_member(self, hello_project, tmp_path):
        """Empirical probe: a git+ spec points into the monorepo, so the deps RUN
        calls pip once per workspace member, each from the same URL's
        ``packages/<member>`` subdirectory, before the framework primer."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        log = tmp_path / "pip.log"
        result, _ = _probe_deps_body(
            deps, tmp_path, with_manifest=False, spec=self._GIT_SPEC, pip_log=log
        )
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
        calls = self._install_calls(log)
        members = self._member_installs(calls)
        assert members == [
            f"install {m} @ {self._GIT_SPEC}#subdirectory=packages/{m}" for m in WORKSPACE_MEMBERS
        ], calls
        primer = next(i for i, c in enumerate(calls) if c.endswith(f" {self._GIT_SPEC}"))
        assert primer == len(members), f"member pre-installs must precede the primer: {calls}"

    def test_pypi_pin_preinstalls_no_workspace_member(self, hello_project, tmp_path):
        """Empirical probe: a PyPI pin resolves the members from the index, so
        the deps RUN makes no ``#subdirectory`` pre-install call at all."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        log = tmp_path / "pip.log"
        result, _ = _probe_deps_body(
            deps, tmp_path, with_manifest=False, spec="osprey-framework==2026.9.0", pip_log=log
        )
        assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
        calls = self._install_calls(log)
        assert self._member_installs(calls) == [], calls
        assert calls == ["install osprey-framework==2026.9.0"], calls

    def test_member_preinstall_failure_is_fatal_for_a_git_spec(self, hello_project, tmp_path):
        """Empirical probe: a git spec carries the ``#subdirectory`` fragment, so a
        member pip cannot install from it fails the build. Falling through would
        resolve the member by name from PyPI, where a commit-pinned build has no
        guarantee the name belongs to this project."""
        deps = self._deps_run_body((hello_project / "Dockerfile").read_text())
        log = tmp_path / "pip.log"
        result, _ = _probe_deps_body(
            deps,
            tmp_path,
            with_manifest=False,
            spec=self._GIT_SPEC,
            pip_log=log,
            fail_subdirectory=True,
        )
        assert result.returncode != 0, f"{result.stdout}\n{result.stderr}"
        calls = self._install_calls(log)
        first = WORKSPACE_MEMBERS[0]
        assert self._member_installs(calls) == [
            f"install {first} @ {self._GIT_SPEC}#subdirectory=packages/{first}"
        ], calls
        assert not any(c.endswith(f" {self._GIT_SPEC}") for c in calls), (
            f"the framework primer ran after a member pre-install failed: {calls}"
        )
        output = result.stdout + result.stderr
        assert f"could not install {first} from the git spec" in output
        assert "resolving from PyPI" not in output

    def test_the_by_hand_build_line_runs_from_the_repo_root(self, hello_project):
        """The header's ``docker build`` line works as typed at the repo root.

        It names the rendered container repo as its context and the recipe
        inside it by path, so no header line changes directory, and the recipe
        it builds is this very render.
        """
        repo = hello_project.parent
        rendered = hello_project / "Dockerfile"
        lines = rendered.read_text().splitlines()
        header = lines[: next(i for i, line in enumerate(lines) if not line.startswith("#"))]
        assert not [line for line in header if "cd " in line], header

        build_lines = [line for line in header if line.startswith("#   docker build")]
        assert len(build_lines) == 1, header
        argv = shlex.split(build_lines[0].lstrip("#"))
        assert argv[:2] == ["docker", "build"], argv

        recipe = repo / argv[argv.index("-f") + 1]
        context = repo / argv[-1]
        assert recipe.is_file(), recipe
        assert context.is_dir(), context
        assert recipe.parent.parent == context, (recipe, context)
        assert recipe.read_bytes() == rendered.read_bytes()

    def test_run_commands_are_valid_shell(self, hello_project, deps_project):
        """Every rendered RUN body must parse under ``/bin/sh -n``.

        A rendered-string assertion cannot catch a shell syntax error — e.g. an
        env-assignment prefix (``VAR=x``) placed before an ``if`` compound, which
        parses fine as text but only fails when a real ``docker build`` runs it.
        Parsing each RUN body with ``sh -n`` guards the wheel-drop conditional
        install (and every other RUN) without needing a container build.
        """
        for project in (hello_project, deps_project):
            for body in self._run_command_bodies((project / "Dockerfile").read_text()):
                result = subprocess.run(
                    ["sh", "-n", "-c", body], capture_output=True, text=True, timeout=60
                )
                assert result.returncode == 0, (
                    f"invalid shell syntax in a rendered RUN body:\n{body}\n{result.stderr}"
                )


def _probe_ca_body(body: str, tmp_path, *, staged: bool, arg: str):
    """Execute the site-CA RUN body in a sandbox with a real shell.

    ``/tmp/ca-ctx`` and the trust-store directory are rewritten to temp dirs
    and a no-op ``update-ca-certificates`` stub shadows any real one on PATH,
    so the probe exercises the gate, the install and the cleanup without a
    container. Returns ``(CompletedProcess, ctx_path, store_path)``.
    """
    ctx = tmp_path / "ca-ctx"
    ctx.mkdir()
    (ctx / ".dockerignore").write_text("")
    if staged:
        (ctx / "site-ca.crt").write_text("-----BEGIN CERTIFICATE-----\n")
    store = tmp_path / "ca-store"
    store.mkdir()
    env = stubbed_env(
        tmp_path, {"update-ca-certificates": "#!/bin/sh\nexit 0\n"}, OSPREY_SITE_CA=arg
    )
    rewritten = body.replace("/tmp/ca-ctx", str(ctx)).replace(
        "/usr/local/share/ca-certificates", str(store)
    )
    return run_body(rewritten, env), ctx, store


def _probe_deps_body(
    body: str,
    tmp_path,
    *,
    with_manifest: bool,
    spec: str = "osprey-framework",
    pip_log=None,
    fail_subdirectory: bool = False,
):
    """Execute the deps-layer RUN body in a sandbox with a real shell.

    ``/tmp/deps-ctx`` (and the apt lists dir) are rewritten to temp dirs, and
    stub ``apt-get``/``pip`` shadow the real ones on PATH: apt-get is a no-op
    and pip succeeds for the primer but exits 1 for any ``-r`` (manifest)
    install, so the probe exercises the manifest branch's failure propagation
    without a container. *spec* is the ``OSPREY_PIP_SPEC`` the RUN sees; with
    *pip_log* set, every pip invocation's argv is appended to that file, one
    line per call; *fail_subdirectory* makes any ``#subdirectory=`` install
    exit 1. Returns ``(CompletedProcess, ctx_path)``.
    """
    rewritten, ctx = deps_sandbox(body, tmp_path)
    if with_manifest:
        (ctx / "osprey-local-requirements.txt").write_text("no-such-dep==0.0.0\n")
    record = f'printf "%s\\n" "$*" >> {shlex.quote(str(pip_log))}\n' if pip_log else ""
    subdir_fails = '*"#subdirectory="*) exit 1 ;; ' if fail_subdirectory else ""
    pip_script = (
        f'#!/bin/sh\n{record}case " $* " in *" -r "*) exit 1 ;; {subdir_fails}*) exit 0 ;; esac\n'
    )
    env = stubbed_env(
        tmp_path,
        {"apt-get": APT_NOOP, "pip": pip_script, "uv": UV_TO_PIP},
        OSPREY_PIP_SPEC=spec,
        OSPREY_DEV="",
        PIP_NO_PROXY="",
    )
    return run_body(rewritten, env), ctx


class TestDockerignore:
    """Security-critical exclusions."""

    @staticmethod
    def _entries(project) -> set[str]:
        return {
            line.strip()
            for line in (project / ".dockerignore").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        }

    def test_secrets_and_host_state_excluded(self, hello_project):
        entries = self._entries(hello_project)
        # Secrets and host state are excluded. The env exclusion is a glob:
        # `.env` alone let the deploy-generated `.env.users` into the
        # image. `var/` is the STATE zone the container mounts its own volume
        # over, so the host's copy is dead weight in the image.
        for required in (".env*", ".venv", ".git", "var/"):
            assert required in entries, f"{required} missing from .dockerignore"
        # .env.example is safe and useful inside the image — must be re-included
        assert "!.env.example" in entries

    def test_the_render_itself_is_not_excluded(self, hello_project):
        """``build/`` must NOT be ignored — it is the deployment being shipped.

        The render IS the deployment, and the project image's context is a
        deployment repo, so an image built with ``build/`` ignored would carry
        no config.yml, no .mcp.json and no Claude Code artifacts — and would
        fail only at runtime, as an agent with nothing configured.

        Asserted as an absence, which is the shape of the mistake: this is the
        one entry whose presence is the bug.
        """
        assert "build/" not in self._entries(hello_project)

    def test_auth_and_production_env_are_excluded(self, hello_project):
        """Named regression guard for the two files that carry live credentials.

        ``.env.auth`` holds the web-terminal password hashes and the sidecar's
        session-signing secrets; ``.env.users`` holds the provider secrets
        a multi-user deploy generates at the project root — the same root the
        render images are then built from, so an unexcluded one is baked into
        every agent image.

        Asserted by **matching** rather than by literal line, and separately
        from :meth:`test_secrets_and_host_state_excluded`, which pins the
        template's own spelling. Today one ``.env*`` glob covers both; a future
        rewrite to explicit entries, or to a narrower pattern, keeps this test
        meaningful either way, and the names stay written down where the reason
        for excluding them is.

        Last-match-wins with negation, the way both git and Docker resolve it —
        a later ``!.env.auth`` would re-expose the file, so polarity is carried
        through the whole scan rather than returning on the first hit. That
        makes ORDER load-bearing, which is why this reads the file's lines
        directly instead of reusing :meth:`_entries`: that helper returns a
        *set*, and resolving a last-match rule over an unordered collection
        would decide ``.env.example``'s fate at random.
        """
        lines = [
            line.strip()
            for line in (hello_project / ".dockerignore").read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]

        def _ignored(name: str) -> bool:
            ignored = False
            for entry in lines:
                pattern = entry[1:] if entry.startswith("!") else entry
                if fnmatch.fnmatch(name, pattern.strip("/")):
                    ignored = not entry.startswith("!")
            return ignored

        for secret in (".env.auth", ".env.users"):
            assert _ignored(secret), f"{secret} would be baked into the image"
        # Positive control: the negation that keeps the documented variable
        # list in the image must still win over the glob that covers it.
        assert not _ignored(".env.example"), ".env.example should stay in the image"

    def test_dockerfile_excluded_but_not_dockerignore(self, hello_project):
        """The wheel layer's ``COPY .dockerignore *.wh[l]`` needs .dockerignore to
        be a guaranteed-present sibling, so it must NOT self-exclude. The
        Dockerfile itself is still excluded (the image needs no build recipe)."""
        entries = self._entries(hello_project)
        assert "Dockerfile" in entries
        assert ".dockerignore" not in entries, (
            ".dockerignore must not self-exclude — the wheel-staging COPY relies on it"
        )

    def test_staged_models_excluded(self, hello_project):
        """Model files staged by hand are qmd build inputs, not image content.

        Pinned with its ``**/`` prefix, which is the one deviation from the
        root-anchored spelling the rest of the list uses: ``services.qmd.models_dir``
        is an absolute host path, so the staging directory can sit anywhere — this
        tree included — and a root-anchored pattern would name nothing while
        gigabytes of GGUF rode into the project image.
        """
        assert "**/prefetched-models/" in self._entries(hello_project)


class TestPackagingExcludePairing:
    """The hatch exclude list and .gitignore are one list, spelled twice.

    Hatchling packages the working tree rather than what git tracks, so a
    directory that must never ship needs both halves: the
    ``[tool.hatch.build]`` exclude keeps it out of the sdist and wheel, the
    ``.gitignore`` entry keeps it out of the repo. Either half alone leaves a
    way in, and the failure is quiet at the moment it is introduced — a staged
    model directory that was gitignored but not excluded produced a
    multi-gigabyte wheel, and nothing said so until someone installed it.

    Asserted as a pairing over the whole list rather than entry by entry, so a
    future exclude added with no ``.gitignore`` sibling fails here too.
    """

    @staticmethod
    def _repo_root() -> pathlib.Path:
        return pathlib.Path(__file__).resolve().parents[2]

    @classmethod
    def _hatch_excludes(cls) -> list[str]:
        with (cls._repo_root() / "pyproject.toml").open("rb") as handle:
            return tomllib.load(handle)["tool"]["hatch"]["build"]["exclude"]

    @classmethod
    def _gitignore_entries(cls) -> set[str]:
        text = (cls._repo_root() / ".gitignore").read_text(encoding="utf-8")
        return {
            line.strip().rstrip("/")
            for line in text.splitlines()
            if line.strip() and not line.startswith("#")
        }

    def test_every_hatch_exclude_is_gitignored(self):
        # Compared with the trailing slash normalized away: .gitignore spells a
        # directory `foo/` and hatch spells it `foo`, and the pairing is about
        # the path, not the punctuation.
        gitignored = self._gitignore_entries()
        for pattern in self._hatch_excludes():
            assert pattern.rstrip("/") in gitignored, (
                f"{pattern} is excluded from the build but not gitignored — "
                "add the matching .gitignore entry"
            )

    def test_staged_models_are_excluded_from_the_distribution(self):
        """Named guard for the pair that motivated the rule."""
        assert "**/prefetched-models" in self._hatch_excludes()
        assert "**/prefetched-models" in self._gitignore_entries()


class TestRegenOwnership:
    """The Dockerfile is build output; a Claude Code regeneration never touches it."""

    def test_regen_never_touches_dockerfile(self, hello_project):
        from osprey.cli.templates.manager import TemplateManager

        dockerfile = hello_project / "Dockerfile"
        original = dockerfile.read_text()
        try:
            dockerfile.write_text("# USER-CUSTOMIZED RECIPE\n")
            result = TemplateManager().regenerate_claude_code(hello_project)

            assert dockerfile.read_text() == "# USER-CUSTOMIZED RECIPE\n"
            touched = set(result["changed"]) | set(result["unchanged"])
            assert "Dockerfile" not in touched
            assert not any("Dockerfile" in f for f in touched)
        finally:
            dockerfile.write_text(original)


# ── The container privilege split ────────────────────────────────────────────


def _instructions(dockerfile_text: str) -> list[tuple[str, str]]:
    """``(instruction, body)`` for every Dockerfile instruction, in file order.

    Line continuations are joined first, so a multi-line ``RUN`` is one entry
    and the sequence is the LAYER sequence — which is what the cache-order
    assertions below are actually about.
    """
    joined = re.sub(r"\\\n", " ", dockerfile_text)
    out: list[tuple[str, str]] = []
    for raw in joined.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if parts[0].isupper() and len(parts[0]) > 1:
            out.append((parts[0], parts[1] if len(parts) > 1 else ""))
    return out


def _render_template(**context) -> str:
    """Render ``Dockerfile.j2`` directly, against a synthetic context.

    The render-conditional line depends on a context key whose real value comes
    from the profile's permission overrides, and no shipped preset denies the
    setup tool yet (the base floor lands with the tiered presets). Rendering the
    template itself is how both sides of the conditional can be pinned now,
    rather than only the side today's presets happen to produce.
    """
    from osprey.cli.templates.manager import TemplateManager

    context.setdefault("project_name", "synthetic")
    context.setdefault("claude_code_cli_version", "1.2.3")
    # EXPOSE/CMD render from the layout table the real render builds in
    # TemplateManager._project_context.
    context.setdefault("port_base", DEFAULT_PORT_BASE)
    context.setdefault("osprey_ports", layout_ports(DEFAULT_PORT_BASE))
    _default_image_facts(context)
    template = TemplateManager().jinja_env.get_template("project/Dockerfile.j2")
    return template.render(**context)


class TestPrivilegeSplit:
    """The image starts as root, drops to `osprey`, and owns the render itself.

    The rendered project is what decides what the agent may do — ``config.yml``,
    ``.mcp.json``, the ``.claude/`` artifacts — so the image leaves it
    root-owned and hands the agent's user only the mutable state. These pin the
    parts of that split that live in the Dockerfile; the entrypoint's own
    behaviour is pinned by ``tests/cli/test_entrypoint_script.py``.
    """

    def test_gosu_is_installed_in_the_apt_layer(self, hello_project):
        """The privilege-drop tool ships in the layer that changes least.

        Not beside the entrypoint that uses it: an apt install in the tail of
        the file would re-run on every render change, and the entrypoint refuses
        to start without gosu rather than running the agent as root.
        """
        tools = TestDockerfileContent._tools_run_body((hello_project / "Dockerfile").read_text())
        assert tools.rstrip().endswith(" gosu"), tools

    def test_no_user_instruction(self, hello_project):
        """A ``USER`` line would make the entrypoint's root-only startup steps
        silent no-ops — it is the entrypoint that drops privileges here."""
        text = (hello_project / "Dockerfile").read_text()
        assert re.search(r"^USER\s", text, flags=re.MULTILINE) is None, (
            "USER instruction present; the entrypoint's gosu drop is the only privilege change"
        )

    def test_entrypoint_names_the_rendered_script(self, hello_project):
        """JSON-array form (no shell wrapper between PID 1 and the script), and
        the path is where the render's own copy lands inside the image."""
        text = (hello_project / "Dockerfile").read_text()
        entrypoints = [body for instr, body in _instructions(text) if instr == "ENTRYPOINT"]
        assert len(entrypoints) == 1, entrypoints
        assert json.loads(entrypoints[0]) == ["/app/hello-docker/build/entrypoint.sh"]

    def test_cmd_is_still_the_web_server(self, hello_project):
        """CMD survives as the entrypoint's ``"$@"``, so the command the image
        runs is unchanged and an override still goes through the drop."""
        text = (hello_project / "Dockerfile").read_text()
        cmds = [body for instr, body in _instructions(text) if instr == "CMD"]
        assert len(cmds) == 1
        assert json.loads(cmds[0])[:2] == ["osprey", "web"]

    def test_runtime_posture_envs(self, hello_project):
        """Both markers the runtime reads out of the image."""
        text = (hello_project / "Dockerfile").read_text()
        assert "ENV OSPREY_RENDER_ZONE_READONLY=1" in text
        assert "ENV OSPREY_RUNTIME_UID=1000:1000" in text

    def test_declared_runtime_uid_matches_the_user_it_creates(self, hello_project):
        """The declared pair is not a second, independently-editable fact.

        Host-side per-user volume seeding chowns to whatever
        ``OSPREY_RUNTIME_UID`` says (deployment/web_terminals/seeding.py), so a
        drift between it and the account the image creates would silently chown
        every seeded volume to a user that does not exist in the image.
        """
        text = (hello_project / "Dockerfile").read_text()
        declared = re.search(r"^ENV OSPREY_RUNTIME_UID=(\d+):(\d+)$", text, flags=re.MULTILINE)
        assert declared, "OSPREY_RUNTIME_UID must be declared as numeric uid:gid"
        user_run = [b for _, b in _instructions(text) if "useradd" in b]
        assert len(user_run) == 1, user_run
        assert f"--uid {declared.group(1)}" in user_run[0]
        assert f"--gid {declared.group(2)}" in user_run[0]
        assert f"groupadd --gid {declared.group(2)}" in user_run[0]

    def test_state_directories_are_precreated(self, hello_project):
        """Every directory the unprivileged user writes to at runtime exists in
        the image before the chown — one created later is created root-owned."""
        text = (hello_project / "Dockerfile").read_text()
        mkdir = [b for _, b in _instructions(text) if b.startswith("mkdir")]
        assert len(mkdir) == 1, mkdir
        targets = mkdir[0].split()[2:]
        for relpath in (
            "var/agent_data",
            "var/agent_data/config-backups",
        ):
            assert f"/app/hello-docker/{relpath}" in targets, relpath
        assert f"/app/hello-docker/{PRE_UPGRADE_AUDIT_RELPATH}" not in mkdir[0]
        assert "api_calls" not in text

    def test_agent_data_dir_is_inside_the_chowned_state_zone(self, hello_project):
        """The agent-data volume mount point is owned by the unprivileged user."""
        text = (hello_project / "Dockerfile").read_text()
        chown = "\n".join(b for _, b in _instructions(text) if "chown" in b)
        mkdir = next(b for _, b in _instructions(text) if b.startswith("mkdir"))
        assert "/app/hello-docker/var/agent_data" in mkdir.split()
        assert re.search(r"chown -R osprey:osprey /app/hello-docker/var(\s|$)", chown), chown

    def test_chown_is_narrowed_to_the_mutable_state(self, hello_project):
        """The blanket `chown -R` of the whole project is gone.

        That single line is what used to hand the agent its own render. What
        replaces it is `var/` plus the knowledge bundle — and hello-world names
        no bundle path, so its image chowns `var/` alone.
        """
        text = (hello_project / "Dockerfile").read_text()
        bodies = [b for _, b in _instructions(text) if "chown" in b]
        assert bodies, "no chown at all — the state zone would be unwritable"
        for body in bodies:
            assert "chown -R osprey:osprey /app/hello-docker " not in body + " ", (
                f"blanket chown of the whole project is back: {body}"
            )
        joined = "\n".join(bodies)
        assert "chown -R osprey:osprey /app/hello-docker/var" in joined
        assert "build/data" not in joined

    def test_bundle_chown_follows_the_configured_path(self):
        """The bundle chown names the directory the profile's bundle path says,
        under the project root where every reader resolves it, guarded on the
        directory because a chown of a missing path fails."""
        text = _render_template(knowledge_bundle_dir="facility/knowledge")
        assert "if [ -d /app/synthetic/facility/knowledge ]; then" in text
        assert "chown -R osprey:osprey /app/synthetic/facility/knowledge;" in text
        assert "/app/synthetic/build/facility" not in text

        moved = _render_template(knowledge_bundle_dir="docs/pages")
        assert "chown -R osprey:osprey /app/synthetic/docs/pages;" in moved
        assert "facility/knowledge" not in moved

    def test_no_bundle_chown_without_a_bundle_path(self):
        for context in ({}, {"knowledge_bundle_dir": ""}):
            bodies = [b for _, b in _instructions(_render_template(**context)) if "chown" in b]
            assert bodies
            assert all("/build/" not in body.replace("/build/config.yml", "") for body in bodies)

    @pytest.mark.parametrize(
        ("config", "expected"),
        [
            (
                {"facility_knowledge.bundle_path": "facility/knowledge"},
                "facility/knowledge",
            ),
            ({"facility_knowledge": {"bundle_path": "./docs//pages/"}}, "docs/pages"),
            ({}, ""),
            ({"facility_knowledge.bundle_path": ""}, ""),
            ({"facility_knowledge.bundle_path": "/srv/bundle"}, ""),
            ({"facility_knowledge.bundle_path": "../bundle"}, ""),
            ({"facility_knowledge.bundle_path": "data/$(id)"}, ""),
        ],
    )
    def test_the_profile_names_the_bundle_directory(self, config, expected):
        """Only a bundle path inside the project reaches the image's chown."""
        from osprey.cli.build_cmd import _profile_knowledge_bundle_dir

        class _Profile:
            def __init__(self, config):
                self.config = config

        assert _profile_knowledge_bundle_dir(_Profile(config)) == expected

    def test_a_bundle_path_the_chown_cannot_carry_is_named(self, capsys):
        """A bundle path the shell line cannot carry is left out with a warning."""
        from osprey.cli.build_cmd import _profile_knowledge_bundle_dir

        class _Profile:
            config = {"facility_knowledge.bundle_path": "data/my pages"}

        assert _profile_knowledge_bundle_dir(_Profile()) == ""
        assert "data/my pages" in " ".join(capsys.readouterr().err.split())

    def test_render_zone_is_not_chowned(self, hello_project):
        """Nothing in the render is handed to the agent's user — the shipped
        presets leave the setup capability in place today, so `config.yml` IS
        chowned; every other path under `build/` is not."""
        text = (hello_project / "Dockerfile").read_text()
        chowned = "\n".join(b for _, b in _instructions(text) if "chown" in b)
        for reserved in (".claude", ".mcp.json", "CLAUDE.md"):
            assert reserved not in chowned, f"{reserved} must stay root-owned"


class TestSetupCapabilityConditional:
    """`build/config.yml` is chowned only for a render that can still edit it.

    The tier boundary is a filesystem fact rather than a permission list: a
    readonly or readwrite render cannot write the file that says what it may do,
    and the admin tier — whose whole purpose is the Config panel — can. These
    render the template against both contexts directly, which is what pins the
    conditional itself; `TestTieredPresetConfigChown` below asks the same
    question of the real `demo` presets that produce each side.
    """

    #: The one line the conditional renders. Matched exactly rather than by the
    #: filename, which the COPY layer's prose mentions for unrelated reasons.
    _CHOWN = "chown osprey:osprey /app/synthetic/build/config.yml"

    def test_no_config_chown_without_the_capability(self):
        text = _render_template(is_setup_patch_capable=False)
        assert self._CHOWN not in text, (
            "config.yml handed to the agent's user for a render that cannot patch it"
        )

    def test_config_chown_with_the_capability(self):
        text = _render_template(is_setup_patch_capable=True)
        assert f"RUN {self._CHOWN}" in text

    def test_absent_context_key_fails_closed(self):
        """A context that never sets the key renders the SAFE side.

        The key is added by one call site; a render path that forgets it must
        produce a locked-down image rather than a quietly writable config.
        """
        text = _render_template()
        assert self._CHOWN not in text

    def test_both_override_spellings_are_read(self):
        """Dotted and nested reach the same rendered key, so both must count.

        The presets write dotted overrides and say so in a comment, but a
        nested `claude_code:` mapping lands on the same key in `config.yml`. A
        privilege check that saw only one spelling would call a profile capable
        no matter what the other spelling denied.
        """
        from osprey.cli.build_cmd import _profile_setup_patch_capable

        tool = "mcp__osprey_workspace__setup_patch"

        class _Profile:
            def __init__(self, config):
                self.config = config

        nested_deny = _Profile({"claude_code": {"permissions": {"deny": [tool]}}})
        assert _profile_setup_patch_capable(nested_deny) is False

        nested_lift = _Profile(
            {"claude_code": {"permissions": {"deny": [tool], "remove_deny": [tool]}}}
        )
        assert _profile_setup_patch_capable(nested_lift) is True

        # A block spelling one `claude_code` path two ways cannot be built —
        # parsing it is refused by
        # `build_profile_load._reject_mixed_claude_code_spellings`, because
        # `config_update_fields` would discard one of the two silently (pinned
        # in tests/cli/test_build_profile.py). The helper still reads every
        # spelling, which is what makes its union exact rather than merely
        # broad: each list is at most one spelling's value.
        mixed = _Profile(
            {
                "claude_code.permissions.deny": [tool],
                "claude_code": {"permissions": {"remove_deny": [tool]}},
            }
        )
        assert _profile_setup_patch_capable(mixed) is True

    @pytest.mark.parametrize(
        "spelling",
        [
            pytest.param(lambda key, value: {f"claude_code.permissions.{key}": value}, id="dotted"),
            pytest.param(
                lambda key, value: {"claude_code.permissions": {key: value}}, id="middle-split"
            ),
            pytest.param(
                lambda key, value: {"claude_code": {"permissions": {key: value}}}, id="nested"
            ),
        ],
    )
    @pytest.mark.parametrize("key,capable", [("deny", False), ("remove_deny", True)])
    def test_the_container_and_the_guard_read_every_spelling_the_same(
        self, spelling, key: str, capable: bool
    ):
        """One reader for one question, across all three split points.

        `claude_code.permissions.deny` can be written as one dotted key, as a
        `claude_code.permissions:` mapping, or fully nested, and all three
        render the same leaf. This helper used to read the first and the third:
        a profile that denied the setup tool through the middle one was reported
        CAPABLE and the image chowned `build/config.yml` to a render whose
        settings.json denies the tool. Both sides now come from
        `renders.render_capability_document`, so the two verdicts are the same
        verdict.
        """
        from osprey.cli.build_cmd import _profile_setup_patch_capable
        from osprey.cli.profile_conventions import is_setup_patch_capable
        from osprey.deployment.web_terminals.roster import render_capability_document

        tool = "mcp__osprey_workspace__setup_patch"
        config = {"claude_code.permissions.deny": [tool]} if key == "remove_deny" else {}
        config.update(spelling(key, [tool]))

        class _Profile:
            def __init__(self, config):
                self.config = config

        guard_verdict = is_setup_patch_capable(render_capability_document(config))
        assert _profile_setup_patch_capable(_Profile(config)) is guard_verdict is capable

    def test_the_floor_does_not_deny_the_setup_tool(self):
        """The parity this whole derivation rests on.

        The capability check reads the PROFILE's deny; it never sees the
        framework's `DENY_DEFAULTS` floor. While the floor is silent about the
        setup tool the two agree — and if the deny ever moved down into the
        floor, every render would read as capable and every image would chown
        its config.yml to the agent.
        """
        from fnmatch import fnmatchcase

        from osprey.agent_runner.tool_names import DENY_DEFAULTS
        from osprey.cli.profile_conventions import SETUP_PATCH_TOOL

        assert not [e for e in DENY_DEFAULTS if fnmatchcase(SETUP_PATCH_TOOL, e)]

    def test_the_build_refuses_a_floor_that_denies_the_setup_tool(self, monkeypatch):
        """And the build says so rather than shipping the widened chown."""
        from osprey.cli.templates import claude_code
        from osprey_connectors.errors import BuildProfileError

        monkeypatch.setattr(
            claude_code, "DENY_DEFAULTS", (*claude_code.DENY_DEFAULTS, "mcp__osprey_workspace__*")
        )
        with pytest.raises(BuildProfileError, match="chown build/config.yml"):
            claude_code._lint_write_tools_are_gated({}, [])

    def test_capability_is_derived_from_the_profile_permissions(self):
        """The value the real render context carries, over the two spellings a
        profile uses: a tier adds the deny, and a higher tier lifts it with
        `remove_deny`. Reading the deny alone would call the admin tier denied.
        """
        from osprey.cli.build_cmd import _profile_setup_patch_capable

        class _Profile:
            def __init__(self, config):
                self.config = config

        tool = "mcp__osprey_workspace__setup_patch"
        assert _profile_setup_patch_capable(_Profile({})) is True
        assert (
            _profile_setup_patch_capable(_Profile({"claude_code.permissions.deny": [tool]}))
            is False
        )
        assert (
            _profile_setup_patch_capable(
                _Profile(
                    {
                        "claude_code.permissions.deny": [tool],
                        "claude_code.permissions.remove_deny": [tool],
                    }
                )
            )
            is True
        )
        assert (
            _profile_setup_patch_capable(
                _Profile({"claude_code.permissions.deny": ["mcp__osprey_workspace__*"]})
            )
            is False
        )


@pytest.fixture(scope="module")
def tiered_render(built_demo: BuiltProject) -> pathlib.Path:
    """The `demo` preset's render — the deployment's own project plus one per
    layer, all from a single `osprey build`: the session's shared build.

    The tier question below is asked of five Dockerfiles out of the same
    render, and rendering per test would pay for the same build five times
    over. Read only.
    """
    return built_demo.build_dir


class TestTieredPresetConfigChown:
    """The conditional above, asked of the presets that actually ship.

    `TestSetupCapabilityConditional` pins both sides of the template branch
    against a synthetic context; this pins that the real preset family lands one
    tier on each side. It is the end of the chain the tiered presets exist for:
    the base preset denies `setup_patch`, the `admin` tier lifts that
    deny with `remove_deny`, `_profile_setup_patch_capable` composes the two into
    the render context, and the difference comes out here as which image hands
    `build/config.yml` to the agent's user.

    Asserted on the rendered Dockerfiles rather than on the context value,
    because the file is what a `docker build` reads.
    """

    @staticmethod
    def _chown_line(project_name: str) -> str:
        return f"RUN chown osprey:osprey /app/{project_name}/build/config.yml"

    @staticmethod
    def _dockerfile(render: pathlib.Path, project_name: str) -> str:
        """The Dockerfile of one project in the shared render.

        The deployment's own project IS the render directory; each render's
        sits beside it under the name `osprey init` wrote into the catalog,
        `<repo>-<render>`.
        """
        root = render if project_name == render.parent.name else render / project_name
        dockerfile = root / "Dockerfile"
        assert dockerfile.exists(), sorted(p.name for p in render.iterdir())
        return dockerfile.read_text()

    def test_admin_render_hands_config_yml_to_the_agent(self, tiered_render):
        """The admin tier keeps the setup capability, so the one file that
        capability exists to edit is chowned to the user the entrypoint drops
        to. Without this line the Config panel and `setup_patch` both fail on a
        root-owned file at runtime — the tier would be admin in name only."""
        project = f"{tiered_render.parent.name}-admin"
        assert self._chown_line(project) in self._dockerfile(tiered_render, project)

    @pytest.mark.parametrize("tier", ["readonly", "readwrite", "logbook", "knowledge"])
    def test_no_other_render_hands_over_config_yml(self, tiered_render, tier):
        """Every tier the base preset's floor still applies to renders the image
        WITHOUT the chown: it cannot rewrite the file that says what it may do,
        whatever else its permission list allows."""
        project = f"{tiered_render.parent.name}-{tier}"
        text = self._dockerfile(tiered_render, project)
        assert self._chown_line(project) not in text
        assert "/build/config.yml" not in "\n".join(
            b for _, b in _instructions(text) if "chown" in b
        )

    def test_the_hosting_deployment_does_not_hand_over_config_yml(self, tiered_render):
        """The base render is the single-user image every deployment starts
        from, and it sits at its own floor: the deny it declares is not lifted
        by anything, so its config.yml stays root-owned too."""
        project = tiered_render.parent.name
        text = self._dockerfile(tiered_render, project)
        assert self._chown_line(project) not in text
        assert "/build/config.yml" not in "\n".join(
            b for _, b in _instructions(text) if "chown" in b
        )

    @pytest.mark.parametrize("tier", [None, "admin", "knowledge", "readonly"])
    def test_every_tier_hands_over_the_knowledge_bundle(self, tiered_render, tier):
        """The preset names its bundle in the facility tree, and each image
        chowns that directory to the agent's user."""
        name = tiered_render.parent.name
        project = name if tier is None else f"{name}-{tier}"
        text = self._dockerfile(tiered_render, project)
        bundle = f"/app/{project}/facility/knowledge"
        assert f"if [ -d {bundle} ]; then" in text
        assert f"chown -R osprey:osprey {bundle};" in text


class TestLayerOrder:
    """A rebuild after a render change must not redo the expensive layers.

    Every project change — a config key, an artifact, a rule — lands in the
    `COPY .` of the deployment, so everything that fetches from a network has to
    sit above it. The privilege split adds instructions to the tail, which is
    exactly where they cost nothing; this pins that they stayed there.
    """

    #: Instructions whose cache key is the build context's content.
    _CONTEXT_FETCHERS = ("apt-get install", "npm install", "pip install", "osprey vendor fetch")

    def test_network_layers_precede_the_deployment_copy(self, hello_project):
        text = (hello_project / "Dockerfile").read_text()
        instructions = _instructions(text)
        copy_at = next(
            i for i, (instr, body) in enumerate(instructions) if body.startswith(". /app/")
        )
        for i, (instr, body) in enumerate(instructions):
            if any(fetch in body for fetch in self._CONTEXT_FETCHERS):
                assert i < copy_at, (
                    f"{instr} {body[:60]!r} fetches from the network after the deployment "
                    "COPY — every render change would re-run it"
                )

    def test_the_tail_after_the_copy_is_only_cheap_local_steps(self, hello_project):
        """What follows the COPY is metadata and two local filesystem steps.

        Named as an allow-list rather than a count so that adding an ENV or a
        LABEL stays free, while an install or a fetch sneaking into the tail
        fails here.
        """
        instructions = _instructions((hello_project / "Dockerfile").read_text())
        copy_at = next(
            i for i, (instr, body) in enumerate(instructions) if body.startswith(". /app/")
        )
        for instr, body in instructions[copy_at + 1 :]:
            assert instr in {"RUN", "ENV", "WORKDIR", "EXPOSE", "ENTRYPOINT", "CMD"}, instr
            if instr == "RUN":
                assert body.split()[0] in {"mkdir", "groupadd", "chown"}, body


# ── Headless browser layer and per-panel image checks ────────────────────────


class TestBrowserLayerAndImageChecks:
    """Every image carries the headless browser; a profile that selects a
    panel with image checks gets those checks too.

    The browser layer is unconditional: the artifact converter needs Chromium
    in every image, and the CANOPY panel's sidecar drives the same headless
    shell, so no profile key decides it. A sidecar panel's ``image_checks`` are
    the per-profile fact. These register a synthetic panel, so the pins do not
    move with what the CANOPY panel asks for, and ask the two questions the
    real render asks: what does the profile's selection put in the Dockerfile
    context (``_profile_image_checks_context``), and what does the template
    make of that context. A tier is a profile like any other here — the one
    that keeps the panel carries the checks, the one that drops it does not —
    and so is the deployment's own project, whose image the dispatch worker
    and the background jobs run.
    """

    #: The synthetic panel's id and what it asks of an image. The first check
    #: carries every character a template with autoescaping would mangle.
    _PANEL = "screens"
    _CHECKS = (
        """python -I -c "import importlib.util as u; print('<ok>')" && test -d data""",
        "python -I -m synthetic.report data/screens --check",
    )

    #: The checks block, exactly as rendered for project ``synthetic``. The
    #: comment is part of the pin: a Dockerfile is read by the operator who
    #: has to explain a failing first build.
    _IMAGE_CHECKS = (
        "\n"
        "# Image checks. Each panel this profile selects may name commands that have to\n"
        "# pass before the image exists; they run from the deployment directory, on the\n"
        "# tree the COPY above just put there, and a failing one fails the build.\n"
        f"RUN cd /app/synthetic && {_CHECKS[0]}\n"
        f"RUN cd /app/synthetic && {_CHECKS[1]}\n"
    )

    #: The one browser install, as every render carries it.
    _BROWSER_INSTALL = "python -m playwright install --with-deps --only-shell chromium"

    class _Profile:
        """The one attribute of a resolved profile the context reads."""

        def __init__(self, *web_panels: str):
            self.web_panels = list(web_panels)

    @pytest.fixture
    def panel(self, monkeypatch):
        """Register the synthetic panel; return its id."""
        from osprey.profiles.sidecar_panels import SIDECAR_PANELS, SidecarPanel

        monkeypatch.setitem(
            SIDECAR_PANELS,
            self._PANEL,
            SidecarPanel(
                "Synthetic screens",
                "tests.synthetic:Sidecar",
                image_checks=self._CHECKS,
            ),
        )
        return self._PANEL

    @staticmethod
    def _context(*web_panels: str) -> dict:
        from osprey.cli.build_cmd import _profile_image_checks_context

        return _profile_image_checks_context(TestBrowserLayerAndImageChecks._Profile(*web_panels))

    @staticmethod
    def _index(instructions: list[tuple[str, str]], instruction: str, fragment: str) -> int:
        hits = [
            i
            for i, (instr, body) in enumerate(instructions)
            if instr == instruction and fragment in body
        ]
        assert len(hits) == 1, (instruction, fragment, hits)
        return hits[0]

    def _assert_browser_once_before_the_wheel(self, text: str) -> None:
        """The browser layer: present, exactly once, after deps and before the wheel drop."""
        instructions = _instructions(text)
        index = self._index
        assert text.count(self._BROWSER_INSTALL) == 1
        assert text.count("ENV PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright\n") == 1
        deps = index(
            instructions,
            "RUN",
            "pip freeze --exclude uv --exclude pip --exclude setuptools --exclude wheel > /opt/osprey/constraints.txt",
        )
        download_host = index(instructions, "ARG", "PLAYWRIGHT_DOWNLOAD_HOST")
        skip_browser = index(instructions, "ARG", "OSPREY_SKIP_BROWSER")
        browser_env = index(instructions, "ENV", "PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright")
        browser = index(instructions, "RUN", "playwright install")
        wheel_copy = index(instructions, "COPY", "*.wh[l]")
        wheel = index(instructions, "RUN", "--force-reinstall")
        layer = [deps, download_host, skip_browser, browser_env, browser, wheel_copy, wheel]
        assert layer == list(range(deps, deps + 7)), (
            "the browser layer is not directly between the deps layer and the wheel drop"
        )

    # -- the context -----------------------------------------------------------

    def test_a_selected_panel_asks_for_its_checks(self, panel):
        assert self._context("artifacts", panel, "jupyter") == {"image_checks": list(self._CHECKS)}

    @pytest.mark.usefixtures("panel")
    def test_an_unselected_panel_asks_for_nothing(self):
        """The registry holds the panel; this profile does not select it."""
        assert self._context("artifacts", "jupyter") == {"image_checks": []}
        assert self._context() == {"image_checks": []}

    @pytest.mark.usefixtures("panel")
    def test_a_profile_with_no_selection_at_all(self):
        profile = self._Profile()
        profile.web_panels = None
        from osprey.cli.build_cmd import _profile_image_checks_context

        assert _profile_image_checks_context(profile) == {"image_checks": []}

    def test_checks_follow_selection_order_and_run_once(self, monkeypatch, panel):
        from osprey.profiles.sidecar_panels import SIDECAR_PANELS, SidecarPanel

        monkeypatch.setitem(
            SIDECAR_PANELS,
            "reports",
            SidecarPanel("Synthetic reports", "tests.synthetic:Reports", image_checks=("true",)),
        )
        assert self._context("reports") == {"image_checks": ["true"]}
        monkeypatch.setitem(
            SIDECAR_PANELS,
            "twin",
            SidecarPanel("Synthetic twin", "tests.synthetic:Twin", image_checks=("true", "false")),
        )
        assert self._context("twin", "reports", panel)["image_checks"] == [
            "true",
            "false",
            *self._CHECKS,
        ]

    def test_the_canopy_panel_is_the_shipped_one_with_checks(self):
        """The CANOPY panel names two checks; jupyter none."""
        from osprey.profiles.sidecar_panels import SIDECAR_PANELS

        assert self._context("jupyter") == {"image_checks": []}
        canopy = SIDECAR_PANELS["canopy"]
        assert len(canopy.image_checks) == 2
        assert self._context(*SIDECAR_PANELS) == {"image_checks": list(canopy.image_checks)}

    def test_the_render_context_carries_the_key(self):
        """The call site: `_repo_render_context` spreads the helper's keys."""
        import inspect

        from osprey.cli import build_cmd

        assert "**_profile_image_checks_context(build_profile)" in inspect.getsource(
            build_cmd._repo_render_context
        )

    # -- the template ----------------------------------------------------------

    def test_the_browser_is_always_present_once_before_the_wheel_layer(self, panel):
        """No key turns the browser on or off: the plain render, a render with
        checks and a render with the checks key empty all carry it once."""
        for text in (
            _render_template(),
            _render_template(image_checks=[]),
            _render_template(**self._context(panel)),
        ):
            self._assert_browser_once_before_the_wheel(text)

    def test_a_profile_without_the_panel_renders_byte_for_byte_as_before(self, panel):
        """Key absent, key empty, and a profile that drops the panel: one text.

        And that text is the checks render with exactly the checks block taken
        out, so nothing else in the file depends on the key.
        """
        plain = _render_template()
        assert _render_template(image_checks=[]) == plain
        assert _render_template(**self._context("artifacts", "jupyter")) == plain
        for word in ("Image checks", "RUN cd /app/"):
            assert word not in plain, word

        full = _render_template(**self._context(panel))
        assert full.count(self._IMAGE_CHECKS) == 1
        assert full.replace(self._IMAGE_CHECKS, "") == plain

    def test_shipped_presets_render_the_browser_everywhere_and_checks_where_canopy_is_shown(
        self, hello_project, tiered_render
    ):
        """The real renders: every project image carries the browser, and the
        checks follow the CANOPY tab.

        The browser is installed once, in the deployment's image; a login's
        image is built FROM that one and so inherits it. The demo shows the
        tab on its own project and on its tiers; its apps never inherit it,
        and hello-world never had it. Whether a render shows it is read from
        the config rendered beside its Dockerfile.
        """
        import yaml

        dockerfiles = [hello_project / "Dockerfile", *sorted(tiered_render.rglob("Dockerfile"))]
        assert len(dockerfiles) >= 7, dockerfiles
        deployments = {hello_project.parent.name, tiered_render.parent.name}
        with_checks, logins = set(), set()
        for dockerfile in dockerfiles:
            # A service's image is not a project's: whatever config sits beside
            # its Dockerfile, it serves no tab.
            beside = dockerfile.parent / "config.yml"
            is_service = dockerfile.parent.parent.name == "services"
            config = yaml.safe_load(beside.read_text()) if beside.is_file() else {}
            panel = ((config.get("web") or {}).get("panels") or {}).get("canopy")
            shown = not is_service and panel is not None and panel.get("enabled", True) is True
            text = dockerfile.read_text()
            if not is_service and config["project_name"] in deployments:
                assert text.count(self._BROWSER_INSTALL) == 1, dockerfile
            elif not is_service:
                assert _instructions(text)[:2] == [
                    ("ARG", "OSPREY_DEPLOYMENT_IMAGE"),
                    ("FROM", "${OSPREY_DEPLOYMENT_IMAGE}"),
                ], dockerfile
                assert self._BROWSER_INSTALL not in text, dockerfile
                logins.add(config["project_name"])
            assert ("RUN cd /app/" in text) is shown, dockerfile
            assert text.count("osprey.integrations.canopy.image_check library") == (
                1 if shown else 0
            ), dockerfile
            if shown:
                with_checks.add(config["project_name"])
        name = tiered_render.parent.name
        assert with_checks == {name, f"{name}-readonly", f"{name}-readwrite", f"{name}-admin"}
        assert with_checks - {name} <= logins

    def test_line_order(self, panel):
        """deps → browser → wheel drop → user → deployment COPY → checks → chown.

        The browser layer needs the Playwright the deps layer resolved and
        must not be rebuilt by a wheel drop; the user is created above the
        COPY, in the part a login's image inherits from the deployment's; a
        check needs the deployment tree and whatever the wheel layer
        installed, and runs before the image hands anything to the runtime
        user.
        """
        text = _render_template(**self._context(panel))
        self._assert_browser_once_before_the_wheel(text)
        instructions = _instructions(text)
        index = self._index

        wheel = index(instructions, "RUN", "--force-reinstall")
        user = index(instructions, "RUN", "groupadd --gid 1000 osprey")
        deployment = index(instructions, "COPY", ". /app/synthetic/")
        state = index(instructions, "RUN", "/app/synthetic/var/spool")
        first = index(instructions, "RUN", f"cd /app/synthetic && {self._CHECKS[0]}")
        second = index(instructions, "RUN", f"cd /app/synthetic && {self._CHECKS[1]}")
        split = index(instructions, "RUN", "chown -R osprey:osprey /app/synthetic/var")

        assert wheel < user < deployment < state
        assert [state, first, second, split] == list(range(state, state + 4))

    def test_checks_render_verbatim(self, panel):
        """No escaping: a check is shell, quotes and all."""
        text = _render_template(**self._context(panel), project_name="demo-readwrite")
        for check in self._CHECKS:
            assert f"\nRUN cd /app/demo-readwrite && {check}\n" in text

    def test_rendered_checks_stay_valid_shell(self, panel):
        text = _render_template(**self._context(panel))
        bodies = [b for i, b in _instructions(text) if i == "RUN"]
        assert len(bodies) == len(
            [b for i, b in _instructions(_render_template()) if i == "RUN"]
        ) + len(self._CHECKS)
        for body in bodies:
            if body.startswith("cd /app/synthetic && "):
                proc = subprocess.run(["sh", "-n", "-c", body], capture_output=True, text=True)
                assert proc.returncode == 0, (body, proc.stderr)

    # -- the two kinds of image -------------------------------------------------

    def test_tier_case(self, panel):
        """Per tier: the tier that keeps the panel, and the render that drops it.

        Each render is built from its own resolved profile into its own
        project (`<repo>-<name>`), so the checks change directory into that
        render's deployment, and the render without the panel is the plain
        image — browser included.
        """
        keeps = _render_template(**self._context("artifacts", panel), project_name="demo-readwrite")
        drops = _render_template(**self._context("artifacts"), project_name="demo-knowledge")

        assert keeps.count(self._BROWSER_INSTALL) == 1
        assert f"RUN cd /app/demo-readwrite && {self._CHECKS[1]}\n" in keeps
        assert drops == _render_template(project_name="demo-knowledge")
        assert drops.count(self._BROWSER_INSTALL) == 1
        assert "RUN cd /app/" not in drops

    def test_tier_case_keeps_its_own_capability_line(self, panel):
        """The two per-profile conditionals do not disturb each other."""
        chown = "RUN chown osprey:osprey /app/synthetic/build/config.yml"
        admin = _render_template(**self._context(panel), is_setup_patch_capable=True)
        instructions = _instructions(admin)
        check = self._index(instructions, "RUN", f"cd /app/synthetic && {self._CHECKS[1]}")
        assert chown in admin
        assert check < self._index(instructions, "RUN", "chown osprey:osprey /app/synthetic/build")
        assert admin.replace(self._IMAGE_CHECKS, "") == _render_template(
            is_setup_patch_capable=True
        )

    def test_base_project_case(self, panel):
        """The deployment's own project selects the panel, so its image — the
        one the dispatch worker and the background jobs run — carries the
        checks beside the browser every image has."""
        text = _render_template(**self._context("artifacts", "jupyter", panel), project_name="demo")

        self._assert_browser_once_before_the_wheel(text)
        runs = [b for i, b in _instructions(text) if i == "RUN" and b.startswith("cd /app/")]
        assert runs == [f"cd /app/demo && {check}" for check in self._CHECKS]
        # Still the same image otherwise: one entrypoint, one privilege drop.
        assert text.replace(
            self._IMAGE_CHECKS.replace("/app/synthetic", "/app/demo"), ""
        ) == _render_template(project_name="demo")


# ── Anti-drift guard ─────────────────────────────────────────────────────────


def _extract_osprey_invocations(dockerfile_text: str) -> list[list[str]]:
    """Extract argv-after-`osprey` for every osprey call in the Dockerfile.

    Handles RUN shell-form (incl. `\\` continuations, `&&`/`;` compounds,
    `if ...; then osprey ...; fi`) and CMD/ENTRYPOINT JSON-array form.
    """
    text = dockerfile_text.replace("\\\n", " ")
    invocations: list[list[str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or parts[0] not in {"RUN", "CMD", "ENTRYPOINT"}:
            continue
        body = parts[1].strip()
        if body.startswith("["):
            token_groups = [json.loads(body)]
        else:
            token_groups = []
            for piece in re.split(r"&&|\|\||;", body):
                try:
                    token_groups.append(shlex.split(piece))
                except ValueError:
                    continue
        for tokens in token_groups:
            if "osprey" in tokens:
                i = tokens.index("osprey")
                invocations.append(tokens[i + 1 :])
    return invocations


def _assert_resolves_in_cli(args: list[str]) -> None:
    """Walk the real click tree: subcommand chain and flags must all exist."""
    ctx = click.Context(cli)
    cmd: click.Command = cli
    i = 0
    chain = ["osprey"]
    while i < len(args) and isinstance(cmd, click.Group):
        name = args[i]
        if name.startswith("-"):
            break
        sub = cmd.get_command(ctx, name)
        assert sub is not None, f"Dockerfile references unknown command: {' '.join(chain)} {name}"
        cmd = sub
        chain.append(name)
        i += 1

    valid_flags: set[str] = set()
    for param in cmd.params:
        valid_flags.update(getattr(param, "opts", []))
        valid_flags.update(getattr(param, "secondary_opts", []))

    for token in args[i:]:
        if token.startswith("--"):
            flag = token.split("=", 1)[0]
            assert flag in valid_flags, (
                f"Dockerfile references unknown flag {flag} for `{' '.join(chain)}` "
                f"(valid: {sorted(valid_flags)})"
            )


class TestCliCrossCheck:
    """Every osprey invocation in the rendered Dockerfile must resolve."""

    def test_all_osprey_invocations_resolve(self, hello_project):
        text = (hello_project / "Dockerfile").read_text()
        invocations = _extract_osprey_invocations(text)
        # Sanity: the template still calls osprey at all. Two today — the
        # offline `vendor fetch` and the `web` entrypoint — and the floor is
        # what keeps a template that stopped calling osprey from passing this
        # by having nothing to check.
        assert len(invocations) >= 2, f"expected >=2 osprey calls, got: {invocations}"
        for args in invocations:
            _assert_resolves_in_cli(args)

    def test_guard_catches_unknown_flag(self):
        """The guard itself must fail on a bogus flag (meta-test)."""
        with pytest.raises(AssertionError, match="unknown flag"):
            _assert_resolves_in_cli(["vendor", "fetch", "--no-such-flag"])

    def test_guard_catches_unknown_command(self):
        with pytest.raises(AssertionError, match="unknown command"):
            _assert_resolves_in_cli(["vendor", "fetch-everything"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestImagePlatform:
    """``images.platform`` is one fact every reader of it names alike."""

    def test_a_stated_platform_is_named_on_the_from_line(self, platform_project):
        text = (platform_project / "Dockerfile").read_text()
        assert (
            "\nFROM --platform=linux/amd64 ${OSPREY_BASE_REGISTRY}/library/"
            f"python:{IMAGE_PYTHON[0]}.{IMAGE_PYTHON[1]}-slim\n"
        ) in text

    def test_the_fit_check_the_argv_the_override_and_the_from_agree(
        self, platform_project, tmp_path
    ):
        """With ``linux/amd64`` stated, every consumer builds for it."""
        import yaml
        from packaging.utils import parse_wheel_filename

        from osprey.cli.build_profile_load import config_image_platform
        from osprey.deployment.compose_generator import write_labels_override
        from osprey.deployment.container_lifecycle import site_image_build_args
        from osprey.deployment.wheel_build import _refuse_unfit_wheel

        repo = platform_project.parent
        profile = yaml.safe_load((repo / "profile.yml").read_text())
        config = yaml.safe_load((platform_project / "config.yml").read_text())
        stated = config_image_platform(profile["config"])
        wheel = "knob-0.1.0-cp312-cp312-manylinux_2_17_x86_64.whl"
        compose = tmp_path / "docker-compose.yml"
        compose.write_text("services:\n  built:\n    build: .\n", encoding="utf-8")
        config["project_root"] = str(tmp_path)
        override = write_labels_override(tmp_path, [compose], config)
        argv = site_image_build_args(config, tmp_path)
        from_line = next(
            line
            for line in (platform_project / "Dockerfile").read_text().splitlines()
            if line.startswith("FROM ")
        )

        _refuse_unfit_wheel(pathlib.Path(wheel), parse_wheel_filename(wheel)[3], repo, stated)
        assert stated == "linux/amd64"
        assert argv[argv.index("--platform") + 1] == stated
        assert yaml.safe_load(override.read_text())["services"]["built"]["platform"] == stated
        assert f"--platform={stated} " in from_line


@pytest.fixture(scope="module")
def platform_project(tmp_path_factory):
    """A deployment whose profile states ``images.platform``."""
    return _render(
        tmp_path_factory.mktemp("dockerfile-platform") / "platform-docker",
        "hello-world",
        "config.images.platform=linux/amd64",
    )
