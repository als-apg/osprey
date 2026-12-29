"""An active-scenario file an older OSPREY wrote keeps the in-process simulator down.

The connectors package pins the reader of the file in its own suite. Connecting
needs a served tree, which only the framework's test helpers build.
"""

from __future__ import annotations

import pytest

from osprey_connectors.archiver._mock_archiver_connector import MockArchiverConnector
from osprey_connectors.control_system._va_in_process_connector import (
    VAInProcessConnector,
    simulation_state_dir,
)
from osprey_connectors.simulation.state import ACTIVE_SCENARIOS_FILENAME
from tests.facility.served_tree import in_process_config, served_tree


@pytest.mark.parametrize("connector_type", [VAInProcessConnector, MockArchiverConnector])
async def test_it_does_not_connect_until_the_one_word_is_replaced(tmp_path, connector_type):
    view = served_tree(tmp_path, {"SR:CH:SP": None})
    state = simulation_state_dir(view) / ACTIVE_SCENARIOS_FILENAME
    state.parent.mkdir(parents=True, exist_ok=True)
    text = "anchor=2026-01-01T00:00:00+00:00\nnominal\n"
    state.write_text(text, encoding="utf-8")
    config = in_process_config(view)

    with pytest.raises((RuntimeError, ValueError), match="write `applied_at="):
        await connector_type().connect(config)

    state.write_text(text.replace("anchor", "applied_at"), encoding="utf-8")
    connector = connector_type()
    await connector.connect(config)
    await connector.disconnect()
