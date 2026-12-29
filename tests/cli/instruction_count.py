"""Model-free word count of the instruction text a rendered project puts in front of the model.

One counting function, used for both sides of the always-on comparison: the old
instruction set (counted at the baseline commit) and the new one. It reads a
render the way Claude Code loads it and counts words (whitespace-separated
tokens) in each part.

The main session reads, before its first turn:

* ``CLAUDE.md``;
* every unconditional ``.claude/rules/*.md`` file (a rule whose frontmatter has
  ``paths:`` loads only when a matching file is touched, so it is left out);
* the body of the output style ``.claude/settings.json`` names;
* the skill listing: each skill's ``name`` and ``description``, for every skill the
  model may invoke (``disable-model-invocation: true`` keeps a skill out of it);
* the helper listing: each ``.claude/agents/*.md`` helper's ``description``.

A helper reads its own prompt (the agent file's body) and, unless its frontmatter
sets ``omitClaudeMd: true``, the project ``CLAUDE.md`` and the unconditional rules.

A deployment with web terminals seeds each login's shared context
(``docker/web-terminal-context/base.md``) as a project rule when a session opens; it
is not in the render's own files, so it is reported apart as ``web_context`` and
added only in the ``*_with_web_context`` totals.

Run from the root of the tree whose instruction set is counted::

    PYTHONPATH=src:.:packages/osprey-connectors/tests ./.venv/bin/python \\
        tests/cli/instruction_count.py --out counts.json

It builds the demo and hello-world presets (``osprey build --skip-deps``) and counts
the root render of each plus every tier login the demo renders.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from osprey.cli.validate_claude_artifacts import _frontmatter_head_length, _parse_frontmatter

#: The presets whose renders are counted; the demo also renders every tier login.
PRESETS = ("demo", "hello-world")

#: Where a deployment keeps the shared context every web-terminal login is seeded with.
WEB_CONTEXT = Path("docker") / "web-terminal-context" / "base.md"


def words(text: str) -> int:
    """The number of whitespace-separated words in *text*."""
    return len(text.split())


def _split(path: Path) -> tuple[dict[str, Any], str]:
    """A markdown file's frontmatter (``{}`` when it has none) and its body."""
    text = path.read_text(encoding="utf-8")
    head = _frontmatter_head_length(text)
    if head is None:
        return {}, text
    return _parse_frontmatter(text) or {}, text[head:]


def _rules(render: Path) -> dict[str, int]:
    """Word count of each unconditional rule, by file name."""
    rules_dir = render / ".claude" / "rules"
    counted: dict[str, int] = {}
    if not rules_dir.is_dir():
        return counted
    for path in sorted(rules_dir.rglob("*.md")):
        meta, body = _split(path)
        if meta.get("paths"):
            continue
        counted[str(path.relative_to(rules_dir))] = words(body)
    return counted


def _output_style(render: Path) -> int:
    """Word count of the body of the output style the project settings select."""
    settings_path = render / ".claude" / "settings.json"
    if not settings_path.is_file():
        return 0
    selected = json.loads(settings_path.read_text(encoding="utf-8")).get("outputStyle")
    styles = render / ".claude" / "output-styles"
    if not selected or not styles.is_dir():
        return 0
    for path in sorted(styles.glob("*.md")):
        meta, body = _split(path)
        if selected in (meta.get("name"), path.stem):
            return words(body)
    return 0


def _skill_listing(render: Path) -> int:
    """Word count of the skill listing: name and description of each invocable skill."""
    total = 0
    for path in sorted((render / ".claude" / "skills").glob("*/SKILL.md")):
        meta, _ = _split(path)
        if meta.get("disable-model-invocation") is True:
            continue
        total += words(str(meta.get("name") or path.parent.name))
        total += words(str(meta.get("description") or ""))
    return total


def _helpers(render: Path) -> dict[str, tuple[dict[str, Any], str]]:
    """Each helper's frontmatter and prompt, by helper name."""
    found: dict[str, tuple[dict[str, Any], str]] = {}
    for path in sorted((render / ".claude" / "agents").glob("*.md")):
        meta, body = _split(path)
        found[str(meta.get("name") or path.stem)] = (meta, body)
    return found


def count_render(render: Path, web_context: Path | None = None) -> dict[str, Any]:
    """Count what the main session and each helper of one render read.

    Args:
        render: A rendered project root (the directory a session runs in).
        web_context: The shared web-terminal context seeded into this render's
            sessions, or None when its sessions are seeded with none.

    Returns:
        ``{"main": {...}, "helpers": {name: {...}}}``; every part is a word count
        and each side carries ``total`` and ``total_with_web_context``.
    """
    claude_md_path = render / "CLAUDE.md"
    claude_md = words(claude_md_path.read_text(encoding="utf-8")) if claude_md_path.is_file() else 0
    rules = _rules(render)
    rules_total = sum(rules.values())
    context = words(web_context.read_text(encoding="utf-8")) if web_context else 0
    helpers = _helpers(render)

    main: dict[str, Any] = {
        "claude_md": claude_md,
        "rules": rules,
        "rules_total": rules_total,
        "output_style": _output_style(render),
        "skill_listing": _skill_listing(render),
        "helper_descriptions": sum(
            words(str(meta.get("description") or "")) for meta, _ in helpers.values()
        ),
        "web_context": context,
    }
    main["total"] = (
        claude_md
        + rules_total
        + main["output_style"]
        + main["skill_listing"]
        + main["helper_descriptions"]
    )
    main["total_with_web_context"] = main["total"] + context

    helper_counts: dict[str, Any] = {}
    for name, (meta, body) in helpers.items():
        omit = meta.get("omitClaudeMd") is True
        entry = {
            "omit_claude_md": omit,
            "prompt": words(body),
            "claude_md": 0 if omit else claude_md,
            "rules": 0 if omit else rules_total,
            "web_context": 0 if omit else context,
        }
        entry["total"] = entry["prompt"] + entry["claude_md"] + entry["rules"]
        entry["total_with_web_context"] = entry["total"] + entry["web_context"]
        helper_counts[name] = entry
    return {"main": main, "helpers": helper_counts}


def count_deployment(repo: Path, label: str) -> dict[str, Any]:
    """Count the root render of a built repo and every web-terminal login it renders.

    Args:
        repo: A built repo (its render root is ``repo/build``).
        label: The key the root render is reported under; a login is ``label/login``.

    Returns:
        Counts by render label, as :func:`count_render` returns them.
    """
    build = repo / "build"
    context_path = build / WEB_CONTEXT
    context = context_path if context_path.is_file() else None
    counts = {label: count_render(build, context)}
    config = yaml.safe_load((build / "config.yml").read_text(encoding="utf-8")) or {}
    renders = ((config.get("modules") or {}).get("web_terminals") or {}).get("renders") or {}
    for login, entry in sorted(renders.items()):
        counts[f"{label}/{login}"] = count_render(repo / entry["project_path"], context)
    return counts


def count_presets(parent: Path) -> dict[str, Any]:
    """Build each preset in :data:`PRESETS` under *parent* and count every render."""
    from tests._builds import init_project, run_build

    counts: dict[str, Any] = {}
    for preset in PRESETS:
        repo = init_project(parent, preset, f"count-{preset}")
        result = run_build(repo)
        if result.exit_code != 0:
            raise RuntimeError(f"osprey build of {preset} failed:\n{result.output}")
        counts.update(count_deployment(repo, preset))
    return counts


def main(argv: list[str] | None = None) -> int:
    """Build the presets, count them, and print or write the JSON."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, default=None, help="write the counts here")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as parent:
        counts = count_presets(Path(parent))
    text = json.dumps(counts, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
