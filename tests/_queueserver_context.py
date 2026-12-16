"""The queueserver keys a hand-built bluesky compose context needs, stated once.

Every product render of ``services/bluesky/docker-compose.yml.j2`` goes through
``compose_generator.render_template``, which spreads what
``_inject_project_metadata`` injects. The queueserver reads five of those keys
with no fallback: the control-identity script's container path and directory,
each lane's identity, and both halves of the guarded-run bind. Tests that
render the template by hand spread :func:`queueserver_context`, which reads
them from the generator itself, so a key the queueserver starts requiring
lands here once instead of in every module that renders it.
"""

from __future__ import annotations

from typing import Any

from osprey.deployment.compose_generator import _inject_project_metadata

#: The injected keys a queueserver reads.
QUEUESERVER_KEYS: tuple[str, ...] = (
    "control_identity_container_path",
    "control_identity_container_dir",
    "lane_control_identities",
    "osprey_guarded_run_mount",
    "osprey_service_container_guarded_run_dir",
)


def queueserver_context(project_name: str = "p") -> dict[str, Any]:
    """The queueserver keys the generator injects for a project named *project_name*."""
    injected = _inject_project_metadata({"project_name": project_name})
    return {key: injected[key] for key in QUEUESERVER_KEYS}
