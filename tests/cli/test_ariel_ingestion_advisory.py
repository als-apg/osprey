"""The build advisory for a remote logbook nothing in the stack ingests."""

from __future__ import annotations

from typing import Any

import pytest

from osprey.cli.build_profile_reach import ariel_ingestion_advisories


def _config(*, source_url: str | None = None, deployed: list[str] | None = None) -> dict[str, Any]:
    """A rendered config carrying the two facts the advisory reads."""
    config: dict[str, Any] = {}
    if deployed is not None:
        config["deployed_services"] = deployed
    if source_url is not None:
        config["ariel"] = {"ingestion": {"source_url": source_url}}
    return config


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_remote_source_with_no_ingesting_service_is_advised(scheme: str) -> None:
    """A deploying render pointed at a remote logbook mirrors nothing."""
    config = _config(
        source_url=f"{scheme}://logbook.example.org/api/entries",
        deployed=["postgresql", "ariel"],
    )

    advisories = ariel_ingestion_advisories(config)

    assert len(advisories) == 1
    assert "template: osprey.ariel_sync" in advisories[0]
    assert f"{scheme}://logbook.example.org/api/entries" in advisories[0]


@pytest.mark.parametrize(
    "config",
    [
        # The service that ingests it is in the stack, so there is nothing to say.
        pytest.param(
            _config(
                source_url="https://logbook.example.org/api/entries",
                deployed=["postgresql", "ariel", "ariel_sync"],
            ),
            id="deployed-ariel-sync",
        ),
        # An attached render deploys nothing, so it ingests nothing by design.
        pytest.param(
            _config(source_url="https://logbook.example.org/api/entries", deployed=[]),
            id="attached-render",
        ),
        # A render with no ``deployed_services`` at all is the same case.
        pytest.param(
            _config(source_url="https://logbook.example.org/api/entries"),
            id="missing-deployed-services-key",
        ),
        # A seed file read from disk is not fetched over the network.
        pytest.param(
            _config(source_url="data/my_logbook.json", deployed=["postgresql", "ariel"]),
            id="local-file-source",
        ),
        # A deployment that runs no ARIEL at all has no source to mirror.
        pytest.param(_config(deployed=["postgresql"]), id="no-ariel-block"),
    ],
)
def test_nothing_left_unmirrored_is_silent(config: dict[str, Any]) -> None:
    assert ariel_ingestion_advisories(config) == []
