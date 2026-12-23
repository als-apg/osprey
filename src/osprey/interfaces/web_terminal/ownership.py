"""Whether this process is looking at a render baked into an image.

Inside an image the project tree, profile included, is re-created from the
image on every container recreation, so nothing written to it from here lasts:
see :data:`RENDER_ZONE_READONLY_ENV`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

#: Set to ``1`` by ``Dockerfile.j2`` on every image the build produces, and by
#: nothing else. Its literal meaning is "the render zone in this image is
#: root-owned"; its consequence is the stronger statement that the whole
#: project tree — profile included — came out of an image and is RE-CREATED
#: FROM THAT IMAGE on every container recreation.
RENDER_ZONE_READONLY_ENV = "OSPREY_RENDER_ZONE_READONLY"


def is_container_render(environ: Mapping[str, str] | None = None) -> bool:
    """Whether this process is looking at a project tree baked into an image.

    The ONE reading of :data:`RENDER_ZONE_READONLY_ENV`. Two callers read it:
    :mod:`osprey.interfaces.web_terminal.app` skips the render-zone writes it
    would make on a host, and the ``setup_patch`` MCP tool refuses to change a
    render's settings. Spelled once so the two cannot come apart on a value
    like ``"true"``.

    Args:
        environ: Environment to read. Defaults to ``os.environ``.
    """
    return (os.environ if environ is None else environ).get(
        RENDER_ZONE_READONLY_ENV, ""
    ).strip() == "1"
