"""The OPC UA rows of this suite, where the installed connectors ship OPC UA.

The framework is also tested against the oldest ``osprey-connectors`` release
it accepts, which predates the OPC UA connector. There its rows skip with one
reason; everywhere else they run. A module that needs the test server imports
``osprey_connectors_tests._opcua_plant`` only under :data:`HAS_OPCUA`, because
the plant imports the connector module.

``test_builtin_type_registration.py`` holds that the package beside this suite
has the connector, so these rows cannot skip at HEAD unnoticed.
"""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from osprey_connectors import types

#: Whether the installed connectors define the ``opcua`` type.
HAS_OPCUA = hasattr(types, "OPCUA")

#: The one skip every OPC UA row carries.
NEEDS_OPCUA = pytest.mark.skipif(not HAS_OPCUA, reason="connectors floor has no OPC UA connector")


def driver_params(names: Iterable[str]) -> list:
    """One parameter per connector name, the ``opcua`` one marked :data:`NEEDS_OPCUA`."""
    return [
        pytest.param(name, id=name, marks=NEEDS_OPCUA if name == "opcua" else ()) for name in names
    ]
