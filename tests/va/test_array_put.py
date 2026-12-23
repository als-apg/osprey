"""A short put to a numeric array is filled to the array's length.

:func:`~osprey.services.virtual_accelerator.serving.array_put.filled` is the
whole rule: one to ``length - 1`` numbers become the full array, zeros after
them, and every other put comes back as the very object it was, for the model
to judge. The served runner applies it where a put enters the server; that,
on both wires, is ``tests/va/test_put_kinds_live.py``.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from osprey.services.virtual_accelerator.serving import array_put
from osprey.services.virtual_accelerator.serving.array_put import filled, miscount

LENGTH = 5


class TestAShortPutIsFilled:
    @pytest.mark.parametrize(
        "value",
        [[1.5, -2.0], (1.5, -2.0), np.array([1.5, -2.0]), np.array([1.5, -2.0], dtype=np.float32)],
        ids=["list", "tuple", "array", "float32 array"],
    )
    def test_the_put_elements_come_first_and_zeros_after(self, value: Any) -> None:
        whole = filled(value, LENGTH, np.float64)

        assert isinstance(whole, np.ndarray)
        assert whole.dtype == np.float64
        assert whole.tolist() == [1.5, -2.0, 0.0, 0.0, 0.0]

    def test_whole_numbers_fill_an_array_of_floats(self) -> None:
        assert filled([1, 2, 3], LENGTH, np.float64).tolist() == [1.0, 2.0, 3.0, 0.0, 0.0]

    @pytest.mark.parametrize("value", [2.5, 3, np.float64(2.5)], ids=["float", "int", "numpy"])
    def test_a_bare_number_counts_as_one_element(self, value: Any) -> None:
        assert filled(value, LENGTH, np.float64).tolist() == [float(value), 0.0, 0.0, 0.0, 0.0]

    def test_one_element_fewer_than_the_length_is_filled(self) -> None:
        assert filled([1.0, 2.0, 3.0, 4.0], LENGTH, np.float64).tolist() == [
            1.0,
            2.0,
            3.0,
            4.0,
            0.0,
        ]

    def test_what_was_put_is_left_as_it_was(self) -> None:
        put = [1.0, 2.0]

        filled(put, LENGTH, np.float64)

        assert put == [1.0, 2.0]

    def test_an_element_that_is_no_finite_number_stays_for_the_model_to_refuse(self) -> None:
        whole = filled([1.0, math.nan], LENGTH, np.float64)

        assert math.isnan(whole[1])
        assert whole[2:].tolist() == [0.0, 0.0, 0.0]


class TestEveryOtherPutIsHandedOnUnchanged:
    @pytest.mark.parametrize(
        "value",
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            np.arange(5.0),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            [],
            np.array([]),
            [[1.0, 2.0], [3.0, 4.0]],
            [[1.0, 2.0], [3.0]],
            ["a", "b"],
            [True, False],
            "12",
            b"12",
            True,
            None,
            [1 + 2j],
        ],
        ids=[
            "the full length",
            "the full length as an array",
            "more than the length",
            "no element",
            "an empty array",
            "two dimensions",
            "a ragged list",
            "texts",
            "bools",
            "a text",
            "bytes",
            "a bool",
            "nothing",
            "a complex number",
        ],
    )
    def test_it_is_the_same_object(self, value: Any) -> None:
        assert filled(value, LENGTH, np.float64) is value

    def test_a_fraction_is_not_cut_to_fill_an_array_of_whole_numbers(self) -> None:
        put = [1.5, 2.5]

        assert filled(put, LENGTH, np.int32) is put

    def test_whole_numbers_fill_an_array_of_whole_numbers(self) -> None:
        whole = filled([4, 5], LENGTH, np.int32)

        assert (whole.dtype, whole.tolist()) == (np.int32, [4, 5, 0, 0, 0])

    def test_signed_whole_numbers_fill_an_unsigned_array_they_fit(self) -> None:
        whole = filled(np.array([4, 65535], dtype=np.int32), LENGTH, np.uint16)

        assert (whole.dtype, whole.tolist()) == (np.uint16, [4, 65535, 0, 0, 0])

    @pytest.mark.parametrize(
        ("put", "dtype"),
        [([4, 70000], np.uint16), ([4, -1], np.uint8), ([40000], np.int16)],
        ids=["above uint16", "below uint8", "above int16"],
    )
    def test_a_number_outside_the_arrays_type_is_not_wrapped(
        self, put: list[int], dtype: Any
    ) -> None:
        """It is filled in its own type, so the model refuses it for its value."""
        whole = filled(put, LENGTH, dtype)

        assert whole.dtype != np.dtype(dtype)
        assert whole.tolist() == [*put, *([0] * (LENGTH - len(put)))]


class TestAnArrayOfAnotherCountIsNamed:
    @pytest.mark.parametrize("count", [0, LENGTH + 1, 3 * LENGTH])
    def test_an_array_of_another_count_has_a_cause(self, count: int) -> None:
        assert miscount(np.zeros(count), LENGTH) == f"expected {LENGTH} values, got {count}"

    def test_an_array_of_the_length_has_none(self) -> None:
        assert miscount(np.zeros(LENGTH), LENGTH) is None

    @pytest.mark.parametrize("value", [1.5, "text", [1.0, 2.0], None])
    def test_what_is_no_array_has_none(self, value: Any) -> None:
        assert miscount(value, LENGTH) is None


def test_the_module_imports_no_server_library() -> None:
    tree = ast.parse(Path(array_put.__file__).read_text(encoding="utf-8"))
    imported = {
        (node.module or "") if isinstance(node, ast.ImportFrom) else alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    }

    assert imported == {"__future__", "numbers", "typing", "numpy"}
