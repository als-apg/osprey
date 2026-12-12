"""A real OPC UA server for the OPC UA connector's tests, and a connector opened on it.

asyncua ships a server beside its client, so the connector is tested against
the protocol's own answers over loopback: no fake driver stands in for it.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from datetime import UTC
from typing import Any
from unittest.mock import patch

from asyncua import Server, ua

from osprey_connectors.control_system._opcua_connector import OPCUAConnector
from osprey_connectors_tests._harness._ports import reserved_port

MODULE = "osprey_connectors.control_system._opcua_connector"
NAMESPACE = "urn:osprey:test:magnets"

CURRENT = f"nsu={NAMESPACE};s=Q1.Current"
MODE = f"nsu={NAMESPACE};s=Q1.Mode"
VALVE = f"nsu={NAMESPACE};s=V1.State"
TEMPERATURE = f"nsu={NAMESPACE};s=Q1.Temperature"
WAVEFORM = f"nsu={NAMESPACE};s=Q1.Waveform"
SETPOINT = f"nsu={NAMESPACE};s=Q1.Setpoint"
MISSING = f"nsu={NAMESPACE};s=Q9.Nothing"

NO_SECURITY = {"policy": "none"}


def quiet_asyncua() -> None:
    """asyncua logs every refused write and closed socket at WARNING or above."""
    logging.getLogger("asyncua").setLevel(logging.CRITICAL)


class Plant:
    """One OPC UA server: a magnet's variables, as a plant would serve them."""

    def __init__(self) -> None:
        # The port is this plant's own among the test processes until stop().
        self._port = ExitStack()
        self.url = f"opc.tcp://127.0.0.1:{self._port.enter_context(reserved_port())}"
        self.server: Server | None = None
        self.index = 0
        self.nodes: dict[str, Any] = {}

    def block(self, **keys: Any) -> dict[str, Any]:
        """The connector block that reaches this server.

        The bound is for a session that is expected to open, so it is long
        enough for a loaded host. A test that waits for a timeout sets its own.
        """
        return {"url": self.url, "security": NO_SECURITY, "timeout_s": 30.0, **keys}

    async def start(self) -> None:
        quiet_asyncua()
        server = Server()
        await server.init()
        server.set_endpoint(self.url)
        index = await server.register_namespace(NAMESPACE)
        folder = await server.nodes.objects.add_object(index, "Q1")

        # An analog item: a 32-bit float with a range and a unit.
        current = await folder.add_variable(
            ua.NodeId("Q1.Current", index), "Current", 1.5, ua.VariantType.Float
        )
        await current.set_writable()
        await current.add_property(0, "EURange", ua.Range(Low=0.0, High=200.0))
        await current.add_property(
            0, "EngineeringUnits", ua.EUInformation(DisplayName=ua.LocalizedText("A"))
        )

        mode = await folder.add_variable(
            ua.NodeId("Q1.Mode", index), "Mode", 2, ua.VariantType.Int16
        )
        await mode.set_writable()

        valve = await folder.add_variable(
            ua.NodeId("V1.State", index), "State", 0, ua.VariantType.Int32
        )
        await valve.set_writable()
        await valve.add_property(
            0, "EnumStrings", [ua.LocalizedText("Closed"), ua.LocalizedText("Open")]
        )

        temperature = await folder.add_variable(
            ua.NodeId("Q1.Temperature", index), "Temperature", 21.5
        )
        waveform = await folder.add_variable(
            ua.NodeId("Q1.Waveform", index), "Waveform", [1.0, 2.0, 3.0]
        )
        # A plain 64-bit float, writable: the setpoint the parity suites write.
        setpoint = await folder.add_variable(ua.NodeId("Q1.Setpoint", index), "Setpoint", 1.0)
        await setpoint.set_writable()

        self.index = index
        self.nodes = {
            CURRENT: current,
            MODE: mode,
            VALVE: valve,
            TEMPERATURE: temperature,
            WAVEFORM: waveform,
            SETPOINT: setpoint,
        }
        await server.start()
        self.server = server

    async def stop(self) -> None:
        try:
            if self.server is not None:
                await self.server.stop()
                self.server = None
        finally:
            self._port.close()

    async def held(self, address: str) -> object:
        """What the server holds for a node, read on the server itself."""
        return await self.nodes[address].read_value()

    async def hold(self, address: str, value: float) -> None:
        """Set a node on the server itself, as the plant would."""
        node = self.nodes[address]
        await node.write_value(value, await node.read_data_type_as_variant_type())


async def connected(plant: Plant, validator: Any = None, **keys: Any) -> OPCUAConnector:
    """A connector with a session to *plant*, checked by *validator* or by none."""
    connector = OPCUAConnector()
    with patch(f"{MODULE}.LimitsValidator.from_config", return_value=validator):
        await connector.connect(plant.block(**keys))
    return connector


@asynccontextmanager
async def served(validator: Any = None, **keys: Any) -> AsyncIterator[tuple[Plant, OPCUAConnector]]:
    """A started plant and a connector on it, both closed on the way out.

    The facility clock is UTC. Writes are whatever the caller's config patch
    and switch make them.
    """
    plant = Plant()
    await plant.start()
    try:
        with patch(f"{MODULE}.get_facility_timezone", return_value=UTC):
            connector = await connected(plant, validator, **keys)
            try:
                yield plant, connector
            finally:
                await connector.disconnect()
    finally:
        await plant.stop()
