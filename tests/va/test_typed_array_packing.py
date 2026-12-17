"""The serving library carries a typed array in its type.

A waveform channel that states an integer ``element_type`` is served as an
``NDVariable`` of that dtype. This file holds the serving library to what the
simulator relies on: packed for PVAccess, a ``uint16`` array is an NTNDArray
whose value array is ``uint16``, of the same elements, and whose dimensions run
fastest first; and on Channel Access an element of an array is as large as the
array byte limit counts it
(:data:`~osprey.services.virtual_accelerator.serving.runner_config.CA_ELEMENT_BYTES`).

The library installs on Linux only; anywhere else the module skips whole.
"""

from __future__ import annotations

import numpy as np
import pytest
from lume.variables import NDVariable

from osprey.services.virtual_accelerator.serving.runner_config import CA_ELEMENT_BYTES

variables = pytest.importorskip(
    "lume_pva_apg.variables", reason="lume-pva-apg installs on Linux only"
)

TYPES = ("float64", "float32", "uint8", "int8", "uint16", "int16", "uint32", "int32")
#: The bytes of one element of each numeric record type of pcaspy.
CA_TYPE_BYTES = {"char": 1, "short": 2, "int": 4, "float": 8}


def _variable(element_type: str) -> tuple[NDVariable, np.ndarray]:
    start = np.arange(6, dtype=element_type).reshape(2, 3)
    variable = NDVariable(
        name="CAM:image", shape=(2, 3), dtype=np.dtype(element_type), default_value=start
    )
    return variable, start


def test_a_uint16_array_is_packed_as_uint16() -> None:
    variable, start = _variable("uint16")
    handler = variables.NDVariableHandler()

    packed = handler.pack_value(variable, handler.create_type(variable), None)

    assert packed["value"].dtype == np.uint16
    np.testing.assert_array_equal(packed["value"], start.reshape(-1))
    unpacked = handler.unpack_value(variable, packed)
    assert unpacked.dtype == np.uint16
    np.testing.assert_array_equal(unpacked, start)


@pytest.mark.parametrize("element_type", TYPES)
def test_each_element_type_is_packed_in_its_type(element_type: str) -> None:
    variable, start = _variable(element_type)
    handler = variables.NDVariableHandler()

    packed = handler.pack_value(variable, handler.create_type(variable), start)

    assert packed["value"].dtype == np.dtype(element_type)
    np.testing.assert_array_equal(handler.unpack_value(variable, packed), start)


def test_the_dimensions_run_fastest_first() -> None:
    """Columns before rows: a standard client reads the array back in its shape."""
    variable, start = _variable("uint16")
    handler = variables.NDVariableHandler()

    packed = handler.pack_value(variable, handler.create_type(variable), start)

    assert [int(dimension["size"]) for dimension in packed["dimension"]] == [3, 2]


@pytest.mark.parametrize("element_type", TYPES)
def test_the_array_limit_counts_what_channel_access_carries(
    element_type: str,
) -> None:
    variable, _start = _variable(element_type)

    spec = variables.NDVariableHandler().ca_pvspec(variable)

    assert spec["count"] == 6
    assert CA_TYPE_BYTES[spec["type"]] == CA_ELEMENT_BYTES[element_type]
