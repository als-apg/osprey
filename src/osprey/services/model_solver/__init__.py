"""The model solver: a simulated model's response, solved on the engine image.

A deployment that declares its own engine packages (``simulation/engines.yaml``)
has those engines installed in the virtual accelerator's image and nowhere
else. The model solver is the door to them for a caller outside that image —
the executor's and the SDK's ``model_response_matrix``: it runs the VA image
with its own command, reads the same simulator view the virtual accelerator
serves, and answers one HTTP request per solve::

    POST /v1/response-matrix
        {"model": str, "correctors": [str, ...], "steps": {address: float},
         "kind": str, "deadline_s": float}
      → 200 {"line": <result line> | null, "stderr_tail": str, "timed_out": bool}
    GET /v1/health → 200

The request names no engine module and no render: the solver resolves the
model's engine from its own render and the engine's module from the image's
registry, so nothing a caller sends is imported by name. Each solve runs
:func:`osprey.simulation.response.solve_and_print` in a child interpreter,
killed at ``deadline_s`` or when the caller hangs up.

This module stays light — the build and the render record import it — and
holds the service's names and :func:`model_solver_endpoints`; the server is
:mod:`osprey.services.model_solver.server`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "COMPOSE_SERVICE",
    "HEALTH_PATH",
    "RESPONSE_MATRIX_PATH",
    "SERVICE_KEY",
    "model_solver_endpoints",
    "solver_port",
]

#: The service's ``services:`` key, ``deployed_services`` entry and port slot.
SERVICE_KEY = "model_solver"

#: The compose service in-network callers dial it by.
COMPOSE_SERVICE = SERVICE_KEY.replace("_", "-")

#: The solve endpoint.
RESPONSE_MATRIX_PATH = "/v1/response-matrix"

#: The liveness endpoint the compose healthcheck asks.
HEALTH_PATH = "/v1/health"


def solver_port(config: Mapping[str, Any]) -> int:
    """``services.model_solver.port``, else the layout's ``model_solver`` slot.

    The one port the service binds inside its container and publishes on the
    host's loopback, so the compose URL and the host URL share it.

    Args:
        config: A rendered ``config.yml``, as a mapping.
    """
    from osprey.port_layout import default_port, resolve_port_base

    services = config.get("services")
    block = services.get(SERVICE_KEY) if isinstance(services, Mapping) else None
    port = block.get("port") if isinstance(block, Mapping) else None
    if port:
        return int(port)
    return default_port(SERVICE_KEY, base=resolve_port_base(config))


def model_solver_endpoints(config: Mapping[str, Any]) -> dict[str, str] | None:
    """Where a render's callers reach its model solver; ``None`` when none is deployed.

    ``docker_url`` is for a caller on the deployment's compose network, which
    reaches the service by its compose name; ``host_url`` for one on the host,
    which reaches the loopback publish.

    Args:
        config: A rendered ``config.yml``, as a mapping.

    Returns:
        ``{"docker_url", "host_url"}``, or ``None`` when ``model_solver`` is not
        in the render's ``deployed_services``.
    """
    deployed = config.get("deployed_services") or ()
    if SERVICE_KEY not in [str(name) for name in deployed]:
        return None
    port = solver_port(config)
    return {
        "docker_url": f"http://{COMPOSE_SERVICE}:{port}",
        "host_url": f"http://127.0.0.1:{port}",
    }
