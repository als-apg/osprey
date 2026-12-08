"""Scaffold Gallery Service — bridges BuildArtifactCatalog + TemplateManager for the web UI.

Stateless service class instantiated per-request with a project directory.
Provides the read operations the gallery consumes via the ``/api/scaffold``
route family: list, content, framework content, diff and the untracked list.
The gallery writes nothing; an artifact becomes the operator's through
``osprey scaffold claim`` and the next ``osprey build``.

Which artifacts are the operator's is the union of the render's
``scaffold.user_owned`` and, on a host, what the project's profile holds
(:mod:`osprey.interfaces.web_terminal.ownership`).
"""

from __future__ import annotations

import contextlib
import difflib
import logging
import re
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from osprey.agent_runner.build_artifacts.catalog import BuildArtifact, BuildArtifactCatalog
from osprey.agent_runner.build_artifacts.ownership import get_user_owned
from osprey.cli.profile_conventions import (
    CONTEXT_BASELINE_FILENAME,
    CONTEXT_RULE_PATH,
    PER_USER_CONTEXT_DIRNAME,
)
from osprey.cli.templates.manager import TemplateManager
from osprey.cli.templates.manifest import load_project_manifest, recorded_claude_md_template
from osprey.interfaces.web_terminal.ownership import (
    generated_project_paths,
    owning_profile_root,
    profile_artifacts,
    reserved_write_channel,
)
from osprey.repo_layout import display_path
from osprey_connectors.config import resolve_env_vars

logger = logging.getLogger(__name__)

_EXT_LANG = {
    ".md": "markdown",
    ".py": "python",
    ".json": "json",
    ".yml": "yaml",
    ".yaml": "yaml",
}

# Front-matter extraction patterns
_FM_RE = re.compile(r"^---\n(.*?)\n---", re.DOTALL)
_PY_FM_RE = re.compile(r'^(?:#!.*\n)?"""\n---\n(.*?)\n---', re.DOTALL)

# Subdirectories under .claude/ to scan for artifact files
_CLAUDE_SUBDIRS = ("agents", "commands", "hooks", "output-styles", "rules", "skills")

# Config-tier files: (relative_path, relative_path) — checked first in scan order
_CONFIG_FILES = (
    ("CLAUDE.md", "CLAUDE.md"),
    (".mcp.json", ".mcp.json"),
    (".claude/settings.json", ".claude/settings.json"),
)


class ScaffoldGalleryService:
    """Service for the Scaffold Gallery web UI.

    Instantiated per-request with the project directory. All methods are
    synchronous since the web terminal runs them in a thread pool.
    """

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir
        self._registry = BuildArtifactCatalog.default(
            claude_md_template=recorded_claude_md_template(load_project_manifest(project_dir))
        )
        self._profile_root = owning_profile_root(project_dir)
        self._manager: TemplateManager | None = None
        self._ctx: dict[str, Any] | None = None
        self._refresh_ownership()

    def _load_config(self) -> dict[str, Any]:
        config_file = self.project_dir / "config.yml"
        if not config_file.exists():
            return {}
        with open(config_file, encoding="utf-8") as f:
            config = resolve_env_vars(yaml.safe_load(f) or {})
        return config if isinstance(config, dict) else {}

    # ── Ownership ─────────────────────────────────────────────────────

    def _refresh_ownership(self) -> None:
        """Read every ownership surface and compute their union."""
        self._config = self._load_config()
        config_owned = [
            name for name in get_user_owned(self._config) if not self._names_generated_output(name)
        ]

        # An artifact sitting in the profile's convention directory is owned
        # whether or not config.yml says so yet: a claim moves it there and the
        # registration follows at the next build.
        self._profile_artifacts = profile_artifacts(self._profile_root)
        self._profile_owned = set(self._profile_artifacts)
        self._user_owned = config_owned + [
            n for n in sorted(self._profile_owned) if n not in config_owned
        ]

    def _names_generated_output(self, name: str) -> bool:
        """Whether an ownership entry points at a file the build generates.

        Checked by every spelling the entry could reach the file under: the
        catalog's path for the name, or the path the name maps to on its own.
        ``hooks/hook-config`` and ``hooks/hook_config.json`` name the same
        generated file, and a check that caught only one spelling would be no
        check at all.
        """
        candidates: set[str] = set()
        art = self._registry.get(name)
        if art is not None:
            candidates.add(art.output_path)
        candidates.add(self._canonical_to_path(name))
        generated = generated_project_paths()
        return any(candidate in generated for candidate in candidates if candidate)

    def _profile_file(self, name: str | None) -> Path | None:
        """The profile's own copy of *name*, when the profile holds one.

        A claim moves the artifact out of the project, so from then on the
        profile file — not the project's — is what the operator means when they
        open it. Only single files qualify: a skill or a service is a whole
        directory the gallery does not show as text.
        """
        if name is None:
            return None
        art = self._profile_artifacts.get(name)
        if art is None or art.is_directory or not art.path.is_file():
            return None
        return art.path

    def _output_path_for(self, name: str) -> str:
        """The project-relative output path a canonical name maps to."""
        art = self._registry.get(name)
        if art is not None:
            return art.output_path
        held = self._profile_artifacts.get(name)
        if held is not None:
            return held.output_path
        return self._canonical_to_path(name)

    def _read_body(self, output_path: str, name: str | None = None) -> str | None:
        """Read an artifact body from the surface that owns it.

        Profile first: a claim moved the artifact there, so that copy is the
        one the next build reads. Otherwise the project tree's copy, which is
        what the agent runs.
        """
        profile_file = self._profile_file(name)
        if profile_file is not None:
            return profile_file.read_text(encoding="utf-8")
        fpath = self.project_dir / output_path
        return self._safe_read(fpath) if fpath.is_file() else None

    # ── List ──────────────────────────────────────────────────────────

    def list_artifacts(self) -> list[dict[str, Any]]:
        """Return all artifacts with status and metadata.

        Filesystem-first: only artifacts whose files exist on disk are
        returned, enriched with registry metadata where available.
        Custom user-owned files (registered via :meth:`register_untracked`)
        are also included.
        """
        result: list[dict[str, Any]] = []
        registry_names: set[str] = set()

        # Phase 1: filesystem-driven discovery
        for _abs_path, rel_path in self._scan_all_files():
            art = self._registry.get_by_output(rel_path)

            if art is not None:
                # Registry-backed artifact that exists on disk
                registry_names.add(art.canonical_name)
                is_owned = art.canonical_name in self._user_owned
                category = (
                    art.canonical_name.split("/")[0] if "/" in art.canonical_name else "config"
                )
                fm = self._read_front_matter_from_disk(rel_path, art)
                summary = fm.get("summary") or art.description
                description = fm.get("description") or art.description

                result.append(
                    {
                        "name": art.canonical_name,
                        "category": category,
                        "summary": summary,
                        "description": description,
                        "output_path": art.output_path,
                        "status": "user-owned" if is_owned else "framework",
                        "custom": False,
                        "language": self._infer_language(art.output_path),
                    }
                )
            elif rel_path == CONTEXT_RULE_PATH:
                # The user's context, written here by web-terminal seeding:
                # neither a template nor the user's file, and read-only
                # because the profile's context files are where it changes.
                result.append(self._seeded_context_entry())
            else:
                # Not in registry — check if it's a registered custom artifact
                canonical = self._path_to_canonical(rel_path)
                if canonical in self._user_owned and canonical not in registry_names:
                    registry_names.add(canonical)
                    fm = self._read_front_matter_from_disk(rel_path)
                    summary = fm.get("summary", "(custom user file)")
                    description = fm.get(
                        "description", "(custom user file — no framework template)"
                    )
                    category = canonical.split("/")[0] if "/" in canonical else "other"
                    result.append(
                        {
                            "name": canonical,
                            "category": category,
                            "summary": summary,
                            "description": description,
                            "output_path": rel_path,
                            "status": "user-owned",
                            "custom": True,
                            "language": self._infer_language(rel_path),
                        }
                    )

        # Phase 2: artifacts the profile holds. A claim moved these out of the
        # project, so the filesystem pass cannot see them — and without this
        # they would vanish from the gallery the moment they were claimed,
        # until the next build copied them back in.
        for name in sorted(self._profile_owned - registry_names):
            held = self._profile_artifacts[name]
            if held.is_directory:
                continue
            art = self._registry.get(name)
            fm = self._front_matter(self._safe_read(held.path) or "")
            fallback = art.description if art is not None else "(profile-owned file)"
            result.append(
                {
                    "name": name,
                    "category": name.split("/")[0] if "/" in name else "other",
                    "summary": fm.get("summary") or fallback,
                    "description": fm.get("description") or fallback,
                    "output_path": held.output_path,
                    "status": "user-owned",
                    "custom": art is None,
                    "language": self._infer_language(held.output_path),
                }
            )

        return result

    def _seeded_context_entry(self) -> dict[str, Any]:
        """The gallery card for the context web-terminal seeding wrote."""
        baseline = display_path(PER_USER_CONTEXT_DIRNAME, CONTEXT_BASELINE_FILENAME)
        extra = display_path(PER_USER_CONTEXT_DIRNAME, "<user>", "extra.md")
        return {
            "name": self._path_to_canonical(CONTEXT_RULE_PATH),
            "category": "rules",
            "summary": "This terminal's user context, seeded from the profile",
            "description": (
                f"Written by web-terminal seeding from the profile's `{baseline}` and "
                f"`{extra}`; edit those files to change it."
            ),
            "output_path": CONTEXT_RULE_PATH,
            "status": "framework",
            "custom": False,
            "language": "markdown",
        }

    # ── Content retrieval ─────────────────────────────────────────────

    def get_content(self, name: str) -> dict[str, Any]:
        """Get the active content for an artifact (always reads from disk)."""
        art = self._registry.get(name)
        if art is None and name == self._path_to_canonical(CONTEXT_RULE_PATH):
            content = self._safe_read(self.project_dir / CONTEXT_RULE_PATH)
            if content is None:
                raise FileNotFoundError(f"Seeded context not found: {CONTEXT_RULE_PATH}")
            return {"content": content, "source": "seeded", "language": "markdown"}
        if art is None:
            return self._get_custom_content(name)

        disk_content = self._read_user_file(art)
        if disk_content is not None:
            source = "user-owned" if art.canonical_name in self._user_owned else "framework"
            return {
                "content": disk_content,
                "source": source,
                "language": self._infer_language(art.output_path),
            }
        # File not on disk — render from template as fallback
        return {
            "content": self._render_framework(art),
            "source": "framework",
            "language": self._infer_language(art.output_path),
        }

    def get_framework_content(self, name: str) -> str:
        """Render and return the framework template content."""
        art = self._get_artifact(name)
        return self._render_framework(art)

    # ── Diff ──────────────────────────────────────────────────────────

    def compute_diff(self, name: str) -> dict[str, Any]:
        """Compute unified diff between framework and user-owned file."""
        art = self._get_artifact(name)
        if art.canonical_name not in self._user_owned:
            raise FileNotFoundError(f"'{name}' is not user-owned — no diff available")

        user_content = self._read_user_file(art)
        if user_content is None:
            raise FileNotFoundError(f"User-owned file not found: {art.output_path}")

        framework_content = self._render_framework(art)
        framework_lines = framework_content.splitlines(keepends=True)
        user_lines = user_content.splitlines(keepends=True)

        diff_lines = list(
            difflib.unified_diff(
                framework_lines,
                user_lines,
                fromfile=f"framework:{art.template_path}",
                tofile=f"yours:{art.output_path}",
            )
        )

        additions = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        deletions = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))

        return {
            "unified_diff": "".join(diff_lines),
            "has_diff": len(diff_lines) > 0,
            "additions": additions,
            "deletions": deletions,
        }

    # ── Untracked file detection ─────────────────────────────────────

    @property
    def _scan_dirs(self) -> tuple[str, ...]:
        """Categories where users may create new .md files (excludes hooks and config)."""
        return tuple(sorted(self._registry.categories - {"config", "hooks"}))

    def scan_untracked(self) -> list[dict[str, Any]]:
        """Find files in .claude/ that are active in Claude Code but not managed.

        Scans .claude/{rules,agents,commands,skills}/ for .md files whose
        output path doesn't match any registered artifact, whose derived
        canonical name isn't already in ``scaffold.user_owned``, and which is
        not in the protected set
        (:func:`~osprey.interfaces.web_terminal.ownership.reserved_write_channel`).
        """
        claude_dir = self.project_dir / ".claude"
        if not claude_dir.is_dir():
            return []

        registered_outputs: set[str] = {a.output_path for a in self._registry.all_artifacts()}

        untracked: list[dict[str, Any]] = []
        for subdir_name in self._scan_dirs:
            subdir = claude_dir / subdir_name
            if not subdir.is_dir():
                continue
            for fpath in sorted(subdir.rglob("*.md")):
                if not fpath.is_file() or fpath.name.startswith("."):
                    continue
                rel_path = str(fpath.relative_to(self.project_dir))
                canonical = self._path_to_canonical(rel_path)
                # A protected file has an owner, and it is not the operator:
                # it is no "unmanaged" file. That includes the per-user skills
                # the build seeds into the render, and a link at an unreserved
                # name onto a reserved file, which is why the resolved path is
                # asked and not only the lexical one.
                if reserved_write_channel(self.project_dir, rel_path) is not None:
                    continue
                if rel_path in registered_outputs:
                    continue
                if canonical in self._user_owned:
                    continue
                preview = self._safe_preview(fpath)
                untracked.append(
                    {
                        "canonical_name": canonical,
                        "output_path": rel_path,
                        "category": canonical.split("/")[0] if "/" in canonical else "other",
                        "preview": preview,
                    }
                )
        return untracked

    @staticmethod
    def _safe_read(fpath: Path) -> str | None:
        """Read a file's text, or None if it is not readable as text."""
        try:
            return fpath.read_text(encoding="utf-8")
        except (UnicodeDecodeError, PermissionError, OSError):
            return None

    @staticmethod
    def _path_to_canonical(rel_path: str) -> str:
        """Derive a canonical name from a relative output path.

        ``.claude/rules/test.md`` -> ``rules/test``. Only ``.md`` is stripped:
        a hook keeps its ``.py``, because that is the name it is owned under
        (the inverse of :meth:`_canonical_to_path`).
        """
        # Strip leading .claude/
        name = rel_path
        name = name.removeprefix(".claude/")
        # Strip .md extension
        return name.removesuffix(".md")

    @staticmethod
    def _canonical_to_path(canonical_name: str) -> str:
        """Convert a canonical name back to a relative output path.

        ``.md`` is appended only to a name that carries no suffix of its own.
        Hook artifacts are executable ``.py`` scripts named by filename in
        ``settings.json``, so the name a hook is known by *includes* its suffix
        (``hooks/osprey_cf_feedback_capture.py``) — appending ``.md`` to that
        would name a file that does not exist, and the body of every claimed
        hook would be stored against a path nothing ever reads back.
        """
        if PurePosixPath(canonical_name).suffix:
            return f".claude/{canonical_name}"
        return f".claude/{canonical_name}.md"

    @staticmethod
    def _safe_preview(fpath: Path, max_chars: int = 200) -> str:
        """Read the first ``max_chars`` characters of a file for preview."""
        try:
            text = fpath.read_text(encoding="utf-8")
            if len(text) <= max_chars:
                return text
            return text[:max_chars] + "..."
        except (UnicodeDecodeError, PermissionError, OSError):
            return "(unable to read)"

    # ── Private helpers ───────────────────────────────────────────────

    def _get_custom_content(self, name: str) -> dict[str, Any]:
        """Read content for a custom user-owned artifact (no framework template)."""
        if name not in self._user_owned:
            raise KeyError(f"Unknown artifact: '{name}'")
        output_path = self._output_path_for(name)
        content = self._read_body(output_path, name)
        if content is None:
            raise FileNotFoundError(f"Custom file not found: {output_path}")
        return {
            "content": content,
            "source": "user-owned",
            "language": self._infer_language(output_path),
        }

    def _scan_all_files(self) -> list[tuple[Path, str]]:
        """Yield all existing Claude Code files as (absolute_path, rel_path) pairs.

        Mirrors ClaudeCodeFileService._collect_targets() but used for prompt
        gallery discovery.  Config-tier files come first, then rglob on each
        subdirectory.
        """
        targets: list[tuple[Path, str]] = []

        # Config-tier files
        for rel_path, _ in _CONFIG_FILES:
            fpath = self.project_dir / rel_path
            if fpath.is_file():
                targets.append((fpath, rel_path))

        # Subdirectory files
        claude_dir = self.project_dir / ".claude"
        for subdir_name in _CLAUDE_SUBDIRS:
            subdir = claude_dir / subdir_name
            if not subdir.is_dir():
                continue
            for fpath in sorted(subdir.rglob("*")):
                if fpath.is_file() and not fpath.name.startswith("."):
                    rel = str(fpath.relative_to(self.project_dir))
                    targets.append((fpath, rel))

        return targets

    def _read_front_matter_from_disk(
        self,
        rel_path: str,
        art: BuildArtifact | None = None,
    ) -> dict[str, str]:
        """Extract front-matter from on-disk content, falling back to rendered template.

        Reads the file at *rel_path* first (reflects user modifications).
        Falls back to ``_render_framework(art)`` only if the file is absent
        AND a ``BuildArtifact`` is provided.  Uses both ``_FM_RE`` and
        ``_PY_FM_RE`` patterns so ``.py`` hook files are handled correctly.
        """
        content: str | None = None
        fpath = self.project_dir / rel_path
        if fpath.is_file():
            with contextlib.suppress(UnicodeDecodeError, PermissionError, OSError):
                content = fpath.read_text(encoding="utf-8")

        if content is None and art is not None:
            try:
                content = self._render_framework(art)
            except Exception:
                return {}

        if content is None:
            return {}
        return self._front_matter(content)

    @staticmethod
    def _front_matter(content: str) -> dict[str, str]:
        """Parse front-matter fields out of artifact text.

        Handles both the markdown form and the ``.py`` hook form, whose
        front-matter sits inside the module docstring.
        """
        match = _FM_RE.match(content) or _PY_FM_RE.match(content)
        if not match:
            return {}

        fields: dict[str, str] = {}
        for line in match.group(1).split("\n"):
            kv = re.match(r'^(\w[\w-]*):\s*"?(.*?)"?\s*$', line)
            if kv:
                fields[kv.group(1)] = kv.group(2)
        return fields

    def _get_artifact(self, name: str) -> BuildArtifact:
        """Look up an artifact by name, raising if unknown."""
        art = self._registry.get(name)
        if art is None:
            raise KeyError(f"Unknown artifact: '{name}'")
        return art

    def _ensure_template_context(self) -> tuple[TemplateManager, dict[str, Any]]:
        """Return cached (manager, context) pair, creating on first call."""
        if self._manager is None:
            self._manager = TemplateManager()
            from osprey.cli.templates.claude_code import build_claude_code_context

            self._ctx = build_claude_code_context(
                self._manager.template_root, self._manager.jinja_env, self.project_dir, self._config
            )
        return self._manager, self._ctx  # type: ignore[return-value]

    def _render_framework(self, art: BuildArtifact) -> str:
        """Render the framework template with the current config context."""
        manager, ctx = self._ensure_template_context()
        claude_code_dir = manager.template_root / "claude_code"
        template_file = claude_code_dir / art.template_path

        if not template_file.exists():
            return f"# Template not found: {art.template_path}\n"

        if template_file.suffix == ".j2":
            template_rel = f"claude_code/{art.template_path}"
            template = manager.jinja_env.get_template(template_rel)
            rendered: str = template.render(**ctx)
            return rendered
        text: str = template_file.read_text(encoding="utf-8")
        return text

    def _read_user_file(self, art: BuildArtifact) -> str | None:
        """Read the user's copy of an artifact from the surface that holds it."""
        return self._read_body(art.output_path, art.canonical_name)

    @staticmethod
    def _infer_language(output_path: str) -> str:
        """Infer language from the output file extension."""
        ext = PurePosixPath(output_path).suffix
        return _EXT_LANG.get(ext, "text")
