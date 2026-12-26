"""Where the deployment root's entries lay before they were regrouped, as tests name them.

``osprey upgrade`` moves each of these paths, no build reads one, and init
writes none. The table is written out here so a test that needs an old path does
not read it from the upgrade entry it may be checking.
"""

from __future__ import annotations

from typing import NamedTuple


class FormerPath(NamedTuple):
    """One old path and the path its contents belong at now, relative to the root."""

    old: str
    new: str
    is_dir: bool = True


FORMER_PATHS: tuple[FormerPath, ...] = (
    FormerPath("data/facility", "facility"),
    FormerPath("rules", "agent/rules"),
    FormerPath("skills", "agent/skills"),
    FormerPath("agents", "agent/agents"),
    FormerPath("commands", "agent/commands"),
    FormerPath("output-styles", "agent/output-styles"),
    FormerPath("hooks", "agent/hooks"),
    FormerPath("web-terminal-context", "agent/context"),
    FormerPath("watchdogs", "agent/watchdogs"),
    FormerPath("data/code_review", "agent/code_review"),
    FormerPath("mcp_servers", "agent/mcp_servers"),
    FormerPath("services", "ops/services"),
    FormerPath("project", "ops/project"),
    FormerPath("scripts", "ops/scripts"),
    FormerPath("osprey.service", "ops/osprey.service", is_dir=False),
    FormerPath("ci-extra.yml", "ops/ci-extra.yml", is_dir=False),
    FormerPath("data/canopy/library", "web/canopy/library"),
    FormerPath("data/canopy/collections", "web/canopy/collections"),
    FormerPath("data/canopy/theme", "web/canopy/theme"),
    FormerPath("data/landing", "web/landing"),
    FormerPath("data/.runtime", "var/runtime"),
    FormerPath("data/bluesky_curve", "var/runtime/bluesky_curve"),
    FormerPath("data/bluesky_va_curve", "var/runtime/bluesky_va_curve"),
    FormerPath("data/bluesky_live_curve", "var/runtime/bluesky_live_curve"),
    FormerPath("data/bluesky_standin_curve", "var/runtime/bluesky_standin_curve"),
)

#: The old directory whose contents all moved elsewhere and which nothing succeeds.
DISSOLVED = "data"

#: The old directory of login files, whose files moved to ``tiers/``.
FORMER_LOGIN_DIR = "personas"  # retired-spelling

#: The profile keys whose values are paths relative to the deployment root;
#: ``*`` stands for any one key or list item.
PATH_KEYS: tuple[str, ...] = (
    "services.*.template",
    "config.code_review.prompt",
    "config.facility_knowledge.bundle_path",
    "config.modules.web_terminals.landing.notices.*",
    "config.services.optimizer.environments_dir",
    "config.services.bluesky.plan_dir",
    "config.services.qmd.models_dir",
    "config.web.panels.canopy.theme_file",
    "dispatch.triggers",
    "optimizer.environments_dir",
    "lifecycle.*.*.cwd",
)
