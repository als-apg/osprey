"""The ARIEL store's connection limit grows with the number of agents.

Every web-terminal user and every dispatch worker runs its own ARIEL search
service, and each opens two pools against the store: the search pool and the
read-only pool the raw-SQL tool uses. Each pool keeps one connection open while
idle. PostgreSQL's stock ``max_connections=100`` therefore caps a deployment
at roughly forty users: a 48-user stack was measured refusing connections
("too many clients") once sixteen of them searched the logbook at once.

The limit is derived from the roster, not configured: base headroom for the
shared services plus one full set of pools per agent.
"""

from __future__ import annotations

import yaml

from osprey.deployment.compose_generator import (
    POSTGRES_BASE_CONNECTIONS,
    POSTGRES_CONNECTIONS_PER_AGENT,
    _resolve_postgres_render_context,
)
from osprey.services.ariel_search.database.connection import (
    READ_ONLY_POOL_MAX_SIZE,
    SEARCH_POOL_MAX_SIZE,
)
from tests.deployment.test_compose_generator import _render_postgres_template


def _config(users: int = 0, workers: int | None = None) -> dict:
    config: dict = {
        "modules": {
            "web_terminals": {
                "enabled": users > 0,
                "users": [f"u{i:02d}" for i in range(users)],
            }
        },
        "deployed_services": ["postgresql"],
        "services": {"postgresql": {}},
    }
    if workers is not None:
        config["deployed_services"].append("dispatch_worker")
        config["services"]["dispatch_worker"] = {"worker_count": workers}
    return config


def test_per_agent_budget_covers_both_pools() -> None:
    """One agent can fill both of its pools; the budget must hold that."""
    assert POSTGRES_CONNECTIONS_PER_AGENT >= SEARCH_POOL_MAX_SIZE + READ_ONLY_POOL_MAX_SIZE


def test_no_roster_keeps_the_stock_limit() -> None:
    ctx = _resolve_postgres_render_context(_config())
    assert ctx["max_connections"] == POSTGRES_BASE_CONNECTIONS == 100


def test_limit_grows_with_the_roster() -> None:
    small = _resolve_postgres_render_context(_config(users=5))["max_connections"]
    large = _resolve_postgres_render_context(_config(users=48))["max_connections"]
    assert small == POSTGRES_BASE_CONNECTIONS + 5 * POSTGRES_CONNECTIONS_PER_AGENT
    assert large == POSTGRES_BASE_CONNECTIONS + 48 * POSTGRES_CONNECTIONS_PER_AGENT


def test_dispatch_workers_count_as_agents() -> None:
    ctx = _resolve_postgres_render_context(_config(users=2, workers=3))
    assert ctx["max_connections"] == POSTGRES_BASE_CONNECTIONS + 5 * POSTGRES_CONNECTIONS_PER_AGENT


def test_rendered_service_sets_the_limit() -> None:
    svc = yaml.safe_load(_render_postgres_template("proj-a", max_connections=724))["services"][
        "postgresql"
    ]
    assert svc["command"] == ["postgres", "-c", "max_connections=724"]
