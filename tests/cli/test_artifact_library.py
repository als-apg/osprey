"""Unit tests for osprey.cli.templates.artifact_library."""

from __future__ import annotations

import pytest

from osprey.cli.templates.artifact_library import (
    ARTIFACT_TYPES,
    list_artifacts,
    resolve_artifact,
    validate_artifacts,
)

# ---------------------------------------------------------------------------
# list_artifacts
# ---------------------------------------------------------------------------


class TestListArtifacts:
    @pytest.mark.parametrize("kind", ["hooks", "rules", "skills", "agents", "output_styles"])
    def test_returns_a_non_empty_list(self, kind):
        names = list_artifacts(kind)
        assert isinstance(names, list)
        assert len(names) > 0

    @pytest.mark.parametrize("kind", ["hooks", "rules", "skills", "agents"])
    def test_is_sorted(self, kind):
        names = list_artifacts(kind)
        assert names == sorted(names)

    @pytest.mark.parametrize(
        ("kind", "known"),
        [
            # Hooks use user-facing short names: osprey_ prefix stripped, underscores → hyphens
            pytest.param(
                "hooks",
                ("approval", "writes-check", "limits", "hook-log", "hook-config"),
                id="hooks",
            ),
            pytest.param(
                "rules", ("safety", "error-handling", "error-diagnosis", "artifacts"), id="rules"
            ),
            pytest.param(
                "skills", ("diagnose", "artifacts", "setup-mode", "session-report"), id="skills"
            ),
            pytest.param("agents", ("channel-finder", "data-visualizer"), id="agents"),
            pytest.param("output_styles", ("control-operator",), id="output_styles"),
        ],
    )
    def test_contains_the_known_artifacts(self, kind, known):
        names = list_artifacts(kind)
        for name in known:
            assert name in names

    @pytest.mark.parametrize("kind", ["rules", "agents", "output_styles"])
    def test_short_names_have_no_template_suffix(self, kind):
        for name in list_artifacts(kind):
            assert not name.endswith(".j2"), f"{kind} name should not end with .j2: {name}"
            assert not name.endswith(".md"), f"{kind} name should not end with .md: {name}"

    def test_hooks_excludes_pycache(self):
        names = list_artifacts("hooks")
        assert "__pycache__" not in names

    def test_hooks_includes_hook_config(self):
        # hook_config.json.j2 is included as "hook-config" short name
        names = list_artifacts("hooks")
        assert "hook-config" in names
        assert "hook_config" not in names  # Raw stem should not appear

    def test_skills_excludes_underscore_dirs(self):
        # e.g. _terminology should be excluded
        names = list_artifacts("skills")
        for name in names:
            assert not name.startswith("_"), f"Skill name should not start with _: {name}"

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown artifact type"):
            list_artifacts("web_panels")

    def test_all_types_covered(self):
        for artifact_type in ARTIFACT_TYPES:
            names = list_artifacts(artifact_type)
            assert isinstance(names, list)
            assert names, f"no {artifact_type} in the built-in library"


# ---------------------------------------------------------------------------
# validate_artifacts
# ---------------------------------------------------------------------------


class TestValidateArtifacts:
    @pytest.mark.parametrize(
        "selection",
        [
            # Hooks use user-facing short names (osprey_ prefix stripped, _ → -)
            pytest.param({"hooks": ["approval", "writes-check"]}, id="hooks"),
            pytest.param({"rules": ["safety", "error-handling"]}, id="rules"),
            pytest.param({"skills": ["diagnose", "setup-mode"]}, id="skills"),
            pytest.param({"agents": ["channel-finder"]}, id="agents"),
            pytest.param({"output_styles": ["control-operator"]}, id="output_styles"),
        ],
    )
    def test_valid_names_pass(self, selection):
        validate_artifacts(selection)

    def test_empty_dict_passes(self):
        validate_artifacts({})

    def test_empty_list_passes(self):
        validate_artifacts({"hooks": [], "rules": []})

    def test_unknown_hook_raises(self):
        with pytest.raises(ValueError) as exc_info:
            validate_artifacts({"hooks": ["nonexistent_hook"]})
        msg = str(exc_info.value)
        assert "nonexistent_hook" in msg
        assert "hooks" in msg

    def test_error_lists_alternatives(self):
        with pytest.raises(ValueError) as exc_info:
            validate_artifacts({"rules": ["nonexistent_rule"]})
        msg = str(exc_info.value)
        # Should list available rules
        assert "safety" in msg or "Available rules:" in msg

    def test_a_helper_named_in_hooks_is_refused(self):
        with pytest.raises(ValueError, match="Remove it from hooks:") as exc_info:
            validate_artifacts({"hooks": ["hook-log"]})
        assert "hooks/hook-log: ships with the hooks that need it." in str(exc_info.value)

    def test_a_hook_that_needs_helpers_passes(self):
        validate_artifacts({"hooks": ["approval"]})

    def test_an_unknown_name_and_a_helper_are_refused_together(self):
        with pytest.raises(ValueError) as exc_info:
            validate_artifacts({"hooks": ["nonexistent_hook", "safety-file"]})
        msg = str(exc_info.value)
        assert "hooks/nonexistent_hook: not found." in msg
        assert "hooks/safety-file: ships with the hooks that need it." in msg

    def test_multiple_invalid_names_all_reported(self):
        with pytest.raises(ValueError) as exc_info:
            validate_artifacts({"hooks": ["bad_hook_1", "bad_hook_2"]})
        msg = str(exc_info.value)
        assert "bad_hook_1" in msg
        assert "bad_hook_2" in msg

    def test_mixed_valid_invalid_raises_for_invalid(self):
        with pytest.raises(ValueError) as exc_info:
            validate_artifacts({"rules": ["safety", "nonexistent_rule"]})
        msg = str(exc_info.value)
        assert "nonexistent_rule" in msg
        # "safety" should not be in the error portion as an invalid entry
        assert "safety" not in msg.split("nonexistent_rule")[0].replace("Available", "")

    def test_did_you_mean_suggestion_for_typo(self):
        with pytest.raises(ValueError) as exc_info:
            validate_artifacts({"rules": ["safty"]})  # typo for "safety"
        msg = str(exc_info.value)
        assert "safety" in msg  # should suggest "safety"

    def test_multiple_types_validated_together(self):
        with pytest.raises(ValueError) as exc_info:
            validate_artifacts(
                {
                    "hooks": ["approval"],  # valid
                    "rules": ["nonexistent"],  # invalid
                    "skills": ["diagnose"],  # valid
                }
            )
        msg = str(exc_info.value)
        assert "nonexistent" in msg
        # The valid entries should not appear as errors
        assert "approval" not in msg.split("nonexistent")[0]
        assert "diagnose" not in msg


# ---------------------------------------------------------------------------
# resolve_artifact
# ---------------------------------------------------------------------------


class TestResolveArtifact:
    def test_resolve_hook_returns_path(self):
        # Hooks use user-facing short names (osprey_ prefix stripped, _ → -)
        path = resolve_artifact("hooks", "approval")
        assert path.exists()
        assert path.is_file()
        assert path.suffix == ".py"

    def test_resolve_hook_correct_name(self):
        path = resolve_artifact("hooks", "writes-check")
        assert "osprey_writes_check" in path.name

    def test_resolve_rule_returns_path(self):
        path = resolve_artifact("rules", "safety")
        assert path.exists()
        assert path.is_file()
        # File may be .md or .md.j2
        assert "safety" in path.stem or "safety" in path.name

    @pytest.mark.parametrize(
        ("artifact_type", "name"),
        [
            # control-system-safety is a .md.j2 template
            pytest.param("rules", "control-system-safety", id="rule-j2-template"),
            pytest.param("agents", "channel-finder", id="agent"),
            pytest.param("output_styles", "control-operator", id="output-style"),
        ],
    )
    def test_resolve_returns_an_existing_file(self, artifact_type, name):
        path = resolve_artifact(artifact_type, name)
        assert path.exists()
        assert path.is_file()

    def test_resolve_skill_returns_directory(self):
        path = resolve_artifact("skills", "diagnose")
        assert path.exists()
        assert path.is_dir()
        assert path.name == "diagnose"

    def test_resolve_skill_directory_contains_skill_md(self):
        path = resolve_artifact("skills", "session-report")
        assert (path / "SKILL.md").exists()

    def test_resolve_unknown_hook_raises(self):
        with pytest.raises(ValueError) as exc_info:
            resolve_artifact("hooks", "nonexistent_hook")
        msg = str(exc_info.value)
        assert "nonexistent_hook" in msg
        assert "hooks" in msg

    def test_resolve_unknown_rule_raises_with_alternatives(self):
        with pytest.raises(ValueError) as exc_info:
            resolve_artifact("rules", "nonexistent_rule")
        msg = str(exc_info.value)
        assert "nonexistent_rule" in msg
        assert "Available rules:" in msg

    def test_resolve_unknown_skill_raises(self):
        with pytest.raises(ValueError) as exc_info:
            resolve_artifact("skills", "unknown_skill")
        msg = str(exc_info.value)
        assert "unknown_skill" in msg

    def test_resolve_bad_type_raises(self):
        with pytest.raises(ValueError, match="Unknown artifact type"):
            resolve_artifact("web_panels", "ariel")

    def test_resolved_paths_are_absolute(self):
        for artifact_type in ARTIFACT_TYPES:
            names = list_artifacts(artifact_type)
            if names:
                path = resolve_artifact(artifact_type, names[0])
                assert path.is_absolute()

    def test_resolve_returns_path_inside_package(self):
        path = resolve_artifact("hooks", "approval")
        # Should be inside the osprey package templates
        assert "osprey" in str(path)
        assert "templates" in str(path)
