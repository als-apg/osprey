"""A bundled helper as tests read it: its row's frontmatter, then its own text.

A helper row writes only the helper file's frontmatter; the text is the
helper's pieces (:func:`osprey.cli.templates.claude_code.helper_body_text`).
Neither ``omitClaudeMd`` nor the text every reader is given is added.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from osprey.cli.templates.claude_code import helper_body_text


def helper_text(jinja_env: Any, name: str, ctx: Mapping[str, Any]) -> str:
    """Bundled helper *name* for *ctx*; empty when its row renders nothing (it is off)."""
    row = jinja_env.get_template(f"claude_code/claude/agents/{name}.md.j2").render(**ctx)
    if not row.strip():
        return ""
    body = helper_body_text(jinja_env, name, ctx)
    return f"{row.rstrip()}\n\n{body}" if body else row
