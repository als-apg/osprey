"""The header of a NumPy array file a waveform's seed names, read without NumPy.

``nominal_file`` may name a ``.npy`` file. ``array_header`` reads its shape and
element type from the file's own header and never loads the data, so it runs
where NumPy is not installed and never unpickles. A file in Fortran order, in
another byte order than the host's, of Python objects, cut short, or that is
no array file is refused with the reason.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

from osprey_facility import behaviour_files
from osprey_facility.behaviour_files import ELEMENT_BYTES, ArrayHeader, array_header, is_array_file

SWAPPED = ">" if sys.byteorder == "little" else "<"


def _saved(tmp_path: Path, array: np.ndarray, **options: bool) -> Path:
    path = tmp_path / "frame.npy"
    np.save(path, array, **options)
    return path


def _refusal(path: Path) -> str:
    with pytest.raises(ValueError) as refused:
        array_header(path)
    return str(refused.value)


@pytest.mark.parametrize(
    ("name", "binary"),
    [
        ("frames/screen.npy", True),
        ("frames/SCREEN.NPY", True),
        ("frames/screen.csv", False),
        ("frames/screen.npy.txt", False),
        ("frames/npy", False),
    ],
)
def test_a_name_that_ends_in_npy_is_an_array_file(name: str, binary: bool) -> None:
    assert is_array_file(name) is binary


def test_header_of_a_uint16_array(tmp_path: Path) -> None:
    array = np.arange(12, dtype=np.uint16).reshape(3, 4)
    path = _saved(tmp_path, array)

    header = array_header(path)

    assert header == ArrayHeader(shape=(3, 4), element_type="uint16", data_offset=128)
    assert path.read_bytes()[header.data_offset :] == array.tobytes()


@pytest.mark.parametrize("stated", sorted(ELEMENT_BYTES))
def test_each_element_type_is_read_from_its_file(tmp_path: Path, stated: str) -> None:
    header = array_header(_saved(tmp_path, np.zeros(5, dtype=stated)))

    assert (header.shape, header.element_type) == ((5,), stated)


def test_a_file_of_format_version_2_is_read(tmp_path: Path) -> None:
    path = tmp_path / "frame.npy"
    array = np.arange(6, dtype=np.int32).reshape(2, 3)
    with path.open("wb") as handle:
        np.lib.format.write_array(handle, array, version=(2, 0))

    header = array_header(path)

    assert (header.shape, header.element_type) == ((2, 3), "int32")
    assert path.read_bytes()[header.data_offset :] == array.tobytes()


@pytest.mark.parametrize(
    ("array", "options", "message"),
    [
        pytest.param(
            np.asfortranarray(np.arange(12, dtype=np.uint16).reshape(3, 4)),
            {},
            "it is in Fortran order",
            id="fortran-order",
        ),
        pytest.param(
            np.arange(12, dtype=np.dtype("uint16").newbyteorder(SWAPPED)),
            {},
            f"its elements are {SWAPPED}u2, not in this machine's byte order",
            id="big-endian",
        ),
        pytest.param(
            np.array([{"a": 1}, None], dtype=object),
            {"allow_pickle": True},
            "it holds Python objects",
            id="object-array",
        ),
        pytest.param(
            np.zeros(3, dtype=np.complex128),
            {},
            "its elements are <c16, none of the element types a waveform states",
            id="element-type-no-waveform-states",
        ),
        pytest.param(
            np.zeros(3, dtype=[("x", "<f8"), ("y", "<f8")]),
            {},
            "it holds records, not numbers",
            id="record-array",
        ),
    ],
)
def test_an_array_no_waveform_can_seed_is_refused(
    tmp_path: Path, array: np.ndarray, options: dict[str, bool], message: str
) -> None:
    assert _refusal(_saved(tmp_path, array, **options)) == message


@pytest.mark.parametrize(
    ("array", "kept", "message"),
    [
        pytest.param(
            np.arange(12, dtype=np.uint16).reshape(3, 4),
            -2,
            "it holds 22 bytes of data, and its header states 24",
            id="truncated-data",
        ),
        pytest.param(
            np.arange(12, dtype=np.uint16), 40, "its header is cut short", id="cut-inside-header"
        ),
    ],
)
def test_a_file_cut_short_is_refused(
    tmp_path: Path, array: np.ndarray, kept: int, message: str
) -> None:
    path = _saved(tmp_path, array)
    path.write_bytes(path.read_bytes()[:kept])

    assert _refusal(path) == message


def test_text_file_named_npy_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "frame.npy"
    path.write_text("1, 2, 3, 4\n", encoding="utf-8")

    assert _refusal(path) == "it is no NumPy array file"


def test_a_header_python_cannot_read_is_refused(tmp_path: Path) -> None:
    """A header an old writer left, its shape in long integers, is no literal here."""
    path = _saved(tmp_path, np.arange(4, dtype=np.uint16))
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"(4,)", b"(4L,", 1))

    assert _refusal(path) == "its header is not readable"


def test_a_header_that_is_code_is_not_run(tmp_path: Path) -> None:
    path = _saved(tmp_path, np.arange(4, dtype=np.uint16))
    raw = bytearray(path.read_bytes())
    call = b"__import__('os').getcwd()"
    raw[10 : 10 + len(call)] = call
    path.write_bytes(bytes(raw))

    assert _refusal(path) == "its header is not readable"


def test_module_imports_only_the_standard_library() -> None:
    tree = ast.parse(Path(behaviour_files.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            imported.add(str(node.module).split(".")[0])

    assert imported <= set(sys.stdlib_module_names), imported - set(sys.stdlib_module_names)
