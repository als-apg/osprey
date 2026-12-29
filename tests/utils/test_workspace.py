"""Tests for cross-layer workspace / config-path resolution helpers.

These functions resolve where a deployment's config and agent-data live. They
read ``OSPREY_CONFIG`` (config location), ``OSPREY_SESSION_ID`` (per-session
data isolation), and the config's ``agent_data.base_dir`` / ``project_root``.

The anchor is the *repo root*, not the directory holding ``config.yml``: the
rendered config lives in the disposable ``build/`` zone, one level below the
repo, so anchoring on its parent would put durable agent data inside the tree
that every ``osprey build`` re-creates. These tests pin that from both sides —
a config in ``build/`` resolves data one level up, while a config sitting at a
directory's root (the shape a container sees) still resolves data beside it.

The autouse ``reset_state_between_tests`` fixture clears ``OSPREY_CONFIG`` /
``CONFIG_FILE`` and the config-cache singleton around every test.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from osprey.utils import workspace as framework_workspace
from osprey.utils.workspace import (
    PROTECTED_PATHS_CONFIG_KEY,
    ProtectedPathsState,
    anchor_protected_entry,
    protected_roots_from_entries,
    read_protected_paths,
    repo_root_for_agent_data,
)
from osprey_connectors.workspace import (
    DEFAULT_AGENT_DATA_BASE_DIR,
    RENDERED_CONFIG_RELPATH,
    load_osprey_config,
    rendered_config_path,
    reset_config_cache,
    resolve_agent_data_root,
    resolve_config_path,
    resolve_path,
    resolve_project_root,
    resolve_shared_data_root,
)


def _write_config(dir_path: Path, body: str) -> Path:
    cfg = dir_path / "config.yml"
    cfg.write_text(body, encoding="utf-8")
    return cfg


def _write_repo(repo: Path, body: str) -> Path:
    """Write *body* as the rendered config of the three-zone repo at *repo*.

    The realistic shape: the config is an output under ``build/``, and the repo
    root above it is what relative paths anchor on.
    """
    build = repo / "build"
    build.mkdir(parents=True, exist_ok=True)
    return _write_config(build, body)


class TestResolveConfigPath:
    def test_uses_osprey_config_env_when_set(self, tmp_path, monkeypatch):
        cfg = tmp_path / "custom.yml"
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_config_path() == cfg

    def test_prefers_the_render_when_standing_in_a_repo(self, tmp_path, monkeypatch):
        """A repo root with a build in it resolves to the rendered config."""
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        _write_repo(tmp_path, "project_root: /somewhere\n")
        monkeypatch.chdir(tmp_path)
        assert resolve_config_path() == tmp_path / RENDERED_CONFIG_RELPATH

    def test_defaults_to_cwd_config_yml(self, tmp_path, monkeypatch):
        """No render below cwd: the container shape, and the not-found report."""
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        monkeypatch.chdir(tmp_path)
        assert resolve_config_path() == tmp_path / "config.yml"

    def test_expands_shell_variables(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MY_PROJECT_DIR", str(tmp_path))
        monkeypatch.setenv("OSPREY_CONFIG", "$MY_PROJECT_DIR/config.yml")
        assert resolve_config_path() == tmp_path / "config.yml"


class TestRenderedConfigPath:
    def test_lands_in_the_build_zone(self, tmp_path):
        assert rendered_config_path(tmp_path) == tmp_path / "build" / "config.yml"

    def test_accepts_a_string_root(self, tmp_path):
        assert rendered_config_path(str(tmp_path)) == tmp_path / "build" / "config.yml"


class TestResolveProjectRoot:
    def test_configured_key_wins(self, tmp_path, monkeypatch):
        """The container case: built at one path, running at another."""
        deployed = tmp_path / "app" / "demo"
        deployed.mkdir(parents=True)
        cfg = _write_repo(tmp_path / "elsewhere", f"project_root: {deployed}\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_project_root({"project_root": str(deployed)}) == deployed

    def test_ignores_a_configured_root_this_machine_lacks(self, tmp_path, monkeypatch):
        """The deployed overlay: a config staged on the host, read in a container.

        The compose generator flattens the host render into
        ``build/services/<svc>/config.yml`` and the service bind-mounts it over
        its own — so ``project_root`` names a HOST directory that the container
        does not have. Anchoring on it would put the agent-data root outside the
        mounted volume; the mount target is filesystem truth.
        """
        cfg = _write_repo(tmp_path, "{}\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_project_root({"project_root": "/build/host/only/proj"}) == tmp_path

    def test_keeps_the_configured_key_without_a_config_file(self, tmp_path, monkeypatch):
        """A ``--runtime-root`` render names the path it will run at, elsewhere."""
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "absent" / "config.yml"))
        monkeypatch.chdir(tmp_path)
        assert resolve_project_root({"project_root": "/app/demo"}) == Path("/app/demo")

    def test_expands_home_in_the_configured_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "deployments" / "demo").mkdir(parents=True)
        assert resolve_project_root({"project_root": "~/deployments/demo"}) == (
            tmp_path / "deployments" / "demo"
        )

    def test_unwraps_the_build_zone_when_the_key_is_absent(self, tmp_path, monkeypatch):
        cfg = _write_repo(tmp_path, "{}\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_project_root({}) == tmp_path

    def test_config_at_a_directory_root_anchors_there(self, tmp_path, monkeypatch):
        """The container layout, whose project directory *is* the render."""
        cfg = _write_config(tmp_path, "{}\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_project_root({}) == tmp_path

    def test_falls_back_to_cwd_without_a_config(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        monkeypatch.chdir(tmp_path)
        assert resolve_project_root({}) == Path.cwd()

    def test_walks_up_to_the_repo_from_an_unbuilt_render(self, tmp_path, monkeypatch):
        """With no config yet, ``build/`` is the render zone and never the anchor."""
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        (tmp_path / "profile.yml").write_text("{}\n")
        (tmp_path / "build").mkdir()
        monkeypatch.chdir(tmp_path / "build")
        assert resolve_project_root({}) == tmp_path

    def test_walks_up_from_a_nested_subdirectory(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        (tmp_path / "profile.yml").write_text("{}\n")
        (tmp_path / "a" / "b").mkdir(parents=True)
        monkeypatch.chdir(tmp_path / "a" / "b")
        assert resolve_project_root({}) == tmp_path

    def test_the_innermost_marker_wins(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        (tmp_path / "profile.yml").write_text("{}\n")
        (tmp_path / "inner" / "build").mkdir(parents=True)
        (tmp_path / "inner" / "profile.yml").write_text("{}\n")
        monkeypatch.chdir(tmp_path / "inner" / "build")
        assert resolve_project_root({}) == tmp_path / "inner"

    def test_a_marker_outranks_a_root_recorded_for_another_machine(self, tmp_path, monkeypatch):
        """The walk sits before the recorded root, as it does in the hook."""
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "absent" / "config.yml"))
        (tmp_path / "profile.yml").write_text("{}\n")
        monkeypatch.chdir(tmp_path)
        assert resolve_project_root({"project_root": "/app/demo"}) == tmp_path

    def test_the_harness_project_dir_is_not_an_input(self, tmp_path, monkeypatch):
        """``CLAUDE_PROJECT_DIR`` is a hook input; the framework anchors on its own cwd."""
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        (tmp_path / "harness").mkdir()
        (tmp_path / "process").mkdir()
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "harness"))
        monkeypatch.chdir(tmp_path / "process")
        assert resolve_project_root({}) == tmp_path / "process"


class TestLoadOspreyConfig:
    def test_loads_parsed_config(self, tmp_path, monkeypatch):
        _write_config(tmp_path, "project_root: /somewhere\nfoo:\n  bar: 7\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))
        config = load_osprey_config()
        assert config["project_root"] == "/somewhere"
        assert config["foo"]["bar"] == 7

    def test_missing_file_returns_empty_dict(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "does_not_exist.yml"))
        assert load_osprey_config() == {}

    def test_resolves_env_var_placeholders(self, tmp_path, monkeypatch):
        _write_config(tmp_path, "system:\n  timezone: ${WS_TZ:-UTC}\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))
        monkeypatch.setenv("WS_TZ", "America/Los_Angeles")
        config = load_osprey_config()
        assert config["system"]["timezone"] == "America/Los_Angeles"


class TestResetConfigCache:
    def test_clears_singleton_and_cache(self, tmp_path, monkeypatch):
        _write_config(tmp_path, "project_root: /x\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(tmp_path / "config.yml"))
        load_osprey_config()  # populates default singleton

        from osprey_connectors import config as config_module

        assert config_module._default_config is not None
        reset_config_cache()
        assert config_module._default_config is None
        assert config_module._default_configurable is None
        assert config_module._config_cache == {}


class TestResolveAgentDataRoot:
    def test_anchors_on_the_repo_root_not_the_render(self, tmp_path, monkeypatch):
        """The property the split turns on: data lands beside ``build/``, not in it."""
        cfg = _write_repo(tmp_path, "agent_data:\n  base_dir: var/agent_data\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_agent_data_root() == (tmp_path / "var" / "agent_data").resolve()

    def test_default_base_dir_is_the_state_zone(self, tmp_path, monkeypatch):
        cfg = _write_repo(tmp_path, f"project_root: {tmp_path}\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_agent_data_root() == (tmp_path / DEFAULT_AGENT_DATA_BASE_DIR).resolve()

    def test_configured_project_root_wins_over_the_config_location(self, tmp_path, monkeypatch):
        """A container config names the runtime root; the build path it came from is stale."""
        runtime_root = tmp_path / "app" / "demo"
        runtime_root.mkdir(parents=True)
        cfg = _write_repo(
            tmp_path, f"project_root: {runtime_root}\nagent_data:\n  base_dir: var/agent_data\n"
        )
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_agent_data_root() == (runtime_root / "var" / "agent_data").resolve()

    def test_absolute_base_dir_is_left_alone(self, tmp_path, monkeypatch):
        elsewhere = tmp_path / "elsewhere"
        cfg = _write_repo(tmp_path, f"agent_data:\n  base_dir: {elsewhere}\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert resolve_agent_data_root() == elsewhere.resolve()

    def test_defaults_when_no_config(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        monkeypatch.chdir(tmp_path)
        assert resolve_agent_data_root() == (tmp_path / DEFAULT_AGENT_DATA_BASE_DIR).resolve()

    def test_session_id_appends_isolation_path(self, tmp_path, monkeypatch):
        cfg = _write_repo(tmp_path, "agent_data:\n  base_dir: var/agent_data\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        monkeypatch.setenv("OSPREY_SESSION_ID", "sess-123")
        expected = (tmp_path / "var" / "agent_data").resolve() / "sessions" / "sess-123"
        assert resolve_agent_data_root() == expected

    def test_no_session_id_has_no_sessions_segment(self, tmp_path, monkeypatch):
        cfg = _write_repo(tmp_path, "agent_data:\n  base_dir: var/agent_data\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        monkeypatch.delenv("OSPREY_SESSION_ID", raising=False)
        assert "sessions" not in resolve_agent_data_root().parts


class TestResolveSharedDataRoot:
    def test_ignores_session_isolation(self, tmp_path, monkeypatch):
        cfg = _write_repo(tmp_path, "agent_data:\n  base_dir: var/agent_data\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        monkeypatch.setenv("OSPREY_SESSION_ID", "sess-123")
        # Shared root must NOT include the per-session segment.
        assert resolve_shared_data_root() == (tmp_path / "var" / "agent_data").resolve()
        assert "sessions" not in resolve_shared_data_root().parts

    def test_anchors_on_the_repo_root_not_the_render(self, tmp_path, monkeypatch):
        cfg = _write_repo(tmp_path, "agent_data:\n  base_dir: var/agent_data\n")
        monkeypatch.setenv("OSPREY_CONFIG", str(cfg))
        assert "build" not in resolve_shared_data_root().parts

    def test_defaults_when_no_config(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OSPREY_CONFIG", raising=False)
        monkeypatch.chdir(tmp_path)
        assert resolve_shared_data_root() == (tmp_path / DEFAULT_AGENT_DATA_BASE_DIR).resolve()

    def test_a_given_config_is_used_without_loading_one(self, tmp_path, monkeypatch):
        import osprey_connectors.workspace as workspace_module

        def _no_load():
            raise AssertionError("a caller holding a config must not trigger a load")

        monkeypatch.setattr(workspace_module, "load_osprey_config", _no_load)
        config = {"project_root": str(tmp_path), "agent_data": {"base_dir": "var/data"}}

        assert resolve_shared_data_root(config) == (tmp_path / "var" / "data").resolve()


class TestRepoRootForAgentData:
    """The anchor that turns an agent-data root back into the repo root."""

    @pytest.mark.parametrize(
        ("root", "base_dir"),
        [
            pytest.param("/srv/repo/var/agent_data", "var/agent_data", id="multi-segment-base-dir"),
            pytest.param("/srv/repo/agent_data", "agent_data", id="single-segment-base-dir"),
            # A root that was not produced by this base_dir: the pre-base_dir answer.
            pytest.param("/srv/repo/elsewhere", "var/agent_data", id="tail-does-not-match"),
        ],
    )
    def test_answers_the_repo_root(self, root, base_dir):
        assert repo_root_for_agent_data(Path(root), base_dir) == Path("/srv/repo")

    @pytest.mark.parametrize("base_dir", ["/data/agent", "/data", "/srv/deploy/data/agent"])
    def test_an_absolute_base_dir_answers_instead_of_raising(self, base_dir):
        """An absolute ``agent_data.base_dir`` must not blow up the caller.

        Regression guard: an absolute base_dir's parts begin with the filesystem
        root, so the tail matched the WHOLE of the root's parts and the
        ``parents[len(tail) - 1]`` index ran off the end — an IndexError, which
        is not what the one caller guards for. Every ``save_data`` evaluates
        this (via ``BaseStore.repo_root``) inside a ``try/except ValueError``,
        so the exception escaped as a crash on artifact save; the gallery's
        candidate list evaluates it too.

        The fallback is the parent, and precisely what that means: the parent is
        an ancestor of everything under the root, so the caller's
        ``relative_to`` SUCCEEDS and produces a wrong-but-plausible pointer
        rather than degrading to a bare filename. No repo-relative pointer
        exists for a root outside the repo; this is the committed baseline's
        answer, kept rather than replaced with an invented one.
        """
        root = Path(base_dir)
        assert repo_root_for_agent_data(root, base_dir) == root.parent


class TestResolvePath:
    def test_absolute_path_returned_unchanged(self, tmp_path, monkeypatch):
        _write_config(tmp_path, f"project_root: {tmp_path}\n")
        monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "config.yml"))
        abs_path = tmp_path / "already" / "absolute"
        assert resolve_path(str(abs_path)) == abs_path

    def test_relative_path_resolved_against_project_root(self, tmp_path, monkeypatch):
        _write_config(tmp_path, f"project_root: {tmp_path}\n")
        monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "config.yml"))
        assert resolve_path("data/limits.json") == tmp_path / "data" / "limits.json"


class TestFrameworkCopiesOfConnectorPrivates:
    """The layout names the framework owns and the connector package spells privately.

    The connector package's resolvers need the repo-root marker and the state
    zone, but those names are the framework's vocabulary, so the package keeps
    its own spelling private and the framework's is the public one. Two
    spellings of one path drift silently; this holds them equal.
    """

    def test_the_repo_root_marker_is_spelled_once(self):
        from osprey.utils import workspace as framework_workspace
        from osprey_connectors import workspace as connector_workspace

        assert framework_workspace.PROFILE_FILENAME == connector_workspace._PROFILE_FILENAME

    def test_the_state_zone_is_spelled_once(self):
        from osprey.utils import workspace as framework_workspace
        from osprey_connectors import workspace as connector_workspace

        assert framework_workspace.STATE_DIR_NAME == connector_workspace._STATE_DIR_NAME
        assert DEFAULT_AGENT_DATA_BASE_DIR.startswith(f"{framework_workspace.STATE_DIR_NAME}/")

    def test_the_runtime_write_keys_are_the_ones_the_config_load_warns_about(self):
        from osprey.settings_registry import registry
        from osprey_connectors import config as connector_config

        assert connector_config._RUNTIME_WRITE_PATH_KEYS == registry().runtime_write_path_keys()

    def test_the_workspace_module_does_not_import_the_settings_registry(self):
        """The executor imports this module; the registry loader parses YAML on first use."""
        import subprocess
        import sys

        probe = (
            "import sys, osprey.utils.workspace; print('osprey.settings_registry' in sys.modules)"
        )
        out = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "False"


#: The framework's source tree, scanned by :class:`TestProfileFileNamedOnce`.
_FRAMEWORK_SRC = Path(__file__).resolve().parents[2] / "src" / "osprey"


def _module_level_profile_names() -> set[tuple[str, str]]:
    """Each ``(module path, name)`` a module assigns the literal ``profile.yml`` to.

    A name whose whole value is the file name: a table listing several root
    entries is not a name for the file, and a row key passed to a lookup is an
    identity, not an assignment. An upgrade entry is not read: it imports
    nothing from the framework and keeps the names of the release it leaves.
    """
    import ast

    from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES

    found: set[tuple[str, str]] = set()
    for path in sorted(_FRAMEWORK_SRC.rglob("*.py")):
        if path.is_relative_to(DEPLOYMENT_ENTRIES):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for statement in tree.body:
            if isinstance(statement, ast.Assign):
                targets, value = statement.targets, statement.value
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                targets, value = [statement.target], statement.value
            else:
                continue
            if isinstance(value, ast.Constant) and value.value == "profile.yml":
                relative = path.relative_to(_FRAMEWORK_SRC.parent).as_posix()
                found.update(
                    (relative, target.id) for target in targets if isinstance(target, ast.Name)
                )
    return found


class TestProfileFileNamedOnce:
    """``profile.yml`` is spelled once in the framework, in its root-declaration row.

    Every module-level name for the file is an alias of that row. The hook
    script is the one exception: it ships into deployments and runs without the
    framework importable, so it keeps a private copy.
    """

    def test_only_the_hook_script_assigns_the_literal(self):
        assert _module_level_profile_names() == {
            ("osprey/templates/claude_code/claude/hooks/osprey_hook_log.py", "PROFILE_MARKER"),
        }

    def test_the_aliases_are_the_row(self):
        from osprey.cli import build_posture_check, build_profile_resolve, repo_resolver
        from osprey.facility import settings
        from osprey.repo_layout import entry
        from osprey.utils import workspace

        row_path = entry("profile.yml").path
        assert workspace.PROFILE_FILENAME == row_path
        assert repo_resolver.PROFILE_FILENAME == row_path
        assert build_profile_resolve.PROFILE_FILENAME == row_path
        assert build_posture_check.PROFILE_FILENAME == row_path
        assert settings.PROFILE_SOURCE == row_path


class TestReadProtectedPaths:
    """The one interpreter of the rendered protected-path key."""

    def test_a_list_of_strings_is_present_in_order(self):
        reading = read_protected_paths({PROTECTED_PATHS_CONFIG_KEY: ["plans", "/etc/osprey"]})

        assert reading.state is ProtectedPathsState.PRESENT
        assert reading.present
        assert reading.entries == ("plans", "/etc/osprey")

    def test_an_empty_list_is_a_valid_set(self):
        reading = read_protected_paths({PROTECTED_PATHS_CONFIG_KEY: []})

        assert reading.state is ProtectedPathsState.PRESENT
        assert reading.entries == ()

    def test_placeholders_and_home_are_returned_verbatim(self):
        entries = ["~/plans", "${PLAN_DIR}/x"]
        reading = read_protected_paths({PROTECTED_PATHS_CONFIG_KEY: entries})

        assert reading.entries == tuple(entries)

    @pytest.mark.parametrize("config", [{}, None, {"project_root": "/r"}])
    def test_a_config_without_the_key_is_absent(self, config):
        reading = read_protected_paths(config)

        assert reading.state is ProtectedPathsState.ABSENT
        assert not reading.present
        assert reading.entries == ()

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(None, id="null"),
            pytest.param("plans", id="bare-string"),
            pytest.param(["plans", 3], id="list-with-int"),
            pytest.param(["plans", None], id="list-with-null"),
            pytest.param([["plans"]], id="list-with-list"),
            pytest.param([{"path": "plans"}], id="list-with-mapping"),
            pytest.param(["plans", ""], id="list-with-empty-string"),
            pytest.param({"plans": True}, id="mapping"),
            pytest.param(("plans",), id="tuple"),
            pytest.param(True, id="boolean"),
        ],
    )
    def test_anything_but_a_list_of_strings_is_malformed(self, value):
        reading = read_protected_paths({PROTECTED_PATHS_CONFIG_KEY: value})

        assert reading.state is ProtectedPathsState.MALFORMED
        assert not reading.present
        assert reading.entries == ()

    def test_a_non_mapping_config_is_malformed(self):
        assert read_protected_paths(["plans"]).state is ProtectedPathsState.MALFORMED


class TestAnchorProtectedEntry:
    """Placeholders, then ``~``, then the project root; no existence test."""

    def test_a_placeholder_expands_against_the_given_environment(self, tmp_path):
        anchored = anchor_protected_entry(
            "${PLAN_DIR}/x", tmp_path / "repo", environ={"PLAN_DIR": str(tmp_path / "plans")}
        )

        assert anchored.path == (tmp_path / "plans" / "x").resolve()
        assert anchored.protects

    def test_a_placeholder_defaults_to_the_process_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OSPREY_TEST_PLAN_DIR", str(tmp_path / "plans"))

        anchored = anchor_protected_entry("$OSPREY_TEST_PLAN_DIR", tmp_path / "repo")

        assert anchored.path == (tmp_path / "plans").resolve()

    def test_home_is_expanded(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))

        anchored = anchor_protected_entry("~/plans", tmp_path / "repo")

        assert anchored.path == (tmp_path / "home" / "plans").resolve()

    def test_a_placeholder_naming_home_is_expanded_then_anchored(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path / "home"))

        anchored = anchor_protected_entry(
            "${WHERE}/plans", tmp_path / "repo", environ={"WHERE": "~"}
        )

        assert anchored.path == (tmp_path / "home" / "plans").resolve()

    def test_an_absolute_entry_is_kept(self, tmp_path):
        target = tmp_path / "elsewhere" / "prompt.md"

        anchored = anchor_protected_entry(str(target), tmp_path / "repo")

        assert anchored.path == target.resolve()

    def test_a_relative_entry_anchors_at_the_project_root(self, tmp_path):
        anchored = anchor_protected_entry("shared/plans", tmp_path / "repo")

        assert anchored.path == (tmp_path / "repo" / "shared" / "plans").resolve()

    def test_a_relative_entry_climbing_out_lands_at_its_real_location(self, tmp_path):
        anchored = anchor_protected_entry("../shared/plans", tmp_path / "repo")

        assert anchored.path == (tmp_path / "shared" / "plans").resolve()

    def test_a_missing_location_is_still_anchored(self, tmp_path):
        anchored = anchor_protected_entry("not/there/yet", tmp_path)

        assert not (tmp_path / "not").exists()
        assert anchored.protects

    def test_an_unresolved_placeholder_protects_nothing(self, tmp_path):
        anchored = anchor_protected_entry("${OSPREY_TEST_UNSET_VAR}/plans", tmp_path, environ={})

        assert anchored.path is None
        assert anchored.unresolved == ("${OSPREY_TEST_UNSET_VAR}",)
        assert not anchored.protects

    def test_an_entry_inside_a_permitted_root_protects_nothing(self, tmp_path):
        agent_data = tmp_path / "var" / "agent_data"

        anchored = anchor_protected_entry("var/agent_data/notes", tmp_path, [agent_data])

        assert anchored.path == (agent_data / "notes").resolve()
        assert anchored.inside_permitted == agent_data.resolve()
        assert not anchored.protects

    def test_an_entry_naming_a_permitted_root_itself_protects_nothing(self, tmp_path):
        agent_data = tmp_path / "var" / "agent_data"

        assert not anchor_protected_entry(str(agent_data), tmp_path, [agent_data]).protects

    def test_an_entry_beside_a_permitted_root_still_protects(self, tmp_path):
        agent_data = tmp_path / "var" / "agent_data"

        anchored = anchor_protected_entry("var/agent_data_plans", tmp_path, [agent_data])

        assert anchored.inside_permitted is None
        assert anchored.protects

    def test_an_entry_reaching_a_permitted_root_through_a_symlink_protects_nothing(self, tmp_path):
        agent_data = tmp_path / "var" / "agent_data"
        agent_data.mkdir(parents=True)
        (tmp_path / "link").symlink_to(agent_data)

        assert not anchor_protected_entry("link/notes", tmp_path, [agent_data]).protects


class TestProtectedRootsFromEntries:
    """The run-time union: what protects is kept, the rest reported once."""

    @pytest.fixture(autouse=True)
    def _fresh_report_memory(self, monkeypatch):
        monkeypatch.setattr(framework_workspace, "_reported_unprotecting", set())

    def test_keeps_the_entries_that_protect_in_order(self, tmp_path):
        agent_data = tmp_path / "var" / "agent_data"

        roots = protected_roots_from_entries(
            ["plans", "${UNSET_FOR_TEST}", "var/agent_data/x", "/abs/prompt.md"],
            tmp_path,
            [agent_data],
            environ={},
        )

        assert roots == ((tmp_path / "plans").resolve(), Path("/abs/prompt.md").resolve())

    def test_an_entry_that_protects_nothing_is_reported_once(self, tmp_path, caplog):
        agent_data = tmp_path / "var" / "agent_data"
        entries = ["${UNSET_FOR_TEST}/p", "var/agent_data/x"]

        with caplog.at_level(logging.WARNING, logger=framework_workspace.__name__):
            for _ in range(3):
                protected_roots_from_entries(entries, tmp_path, [agent_data], environ={})

        messages = [r.getMessage() for r in caplog.records]
        assert len(messages) == 2, messages
        assert "${UNSET_FOR_TEST}" in messages[0]
        assert "var/agent_data/x" in messages[1]
        assert all(PROTECTED_PATHS_CONFIG_KEY in m for m in messages)

    def test_no_entries_add_no_roots(self, tmp_path):
        assert protected_roots_from_entries([], tmp_path) == ()
