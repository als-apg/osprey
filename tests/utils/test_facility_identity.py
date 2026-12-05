"""The facility identity a runtime reader takes from a render."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from osprey.utils.facility import facility_identity, facility_name, facility_sentence
from osprey_facility.errors import FacilityFileError
from osprey_facility.validate import FACILITY_HEADER
from tests._facility_file import write_facility_document


def _write_facility_file(render_root: Path, identity: object) -> None:
    render_root.mkdir(parents=True, exist_ok=True)
    document = {"schema": FACILITY_HEADER, "identity": identity}
    (render_root / "facility.json").write_text(json.dumps(document), encoding="utf-8")


def test_the_facility_file_names_the_identity(tmp_path: Path):
    _write_facility_file(
        tmp_path, {"code": "demo", "name": "Demo Lab", "description": "A demonstration."}
    )

    assert facility_identity(tmp_path, "other-project") == {
        "code": "demo",
        "name": "Demo Lab",
        "description": "A demonstration.",
    }


def test_a_file_identity_without_a_name_takes_the_project_name(tmp_path: Path):
    _write_facility_file(tmp_path, {"code": "demo"})

    assert facility_identity(tmp_path, "My Project") == {
        "code": "demo",
        "name": "My Project",
        "description": None,
    }


def test_a_file_identity_without_a_name_or_project_name_takes_its_code(tmp_path: Path):
    _write_facility_file(tmp_path, {"code": "demo"})

    assert facility_identity(tmp_path) == {"code": "demo", "name": "demo", "description": None}


def test_no_file_and_a_project_name_is_the_folded_identity(tmp_path: Path):
    identity = facility_identity(tmp_path, "1st-lab")

    assert identity == {"code": "x1st_lab", "name": "1st-lab", "description": None}
    assert identity is not None
    assert identity["code"] == "x1st_lab"


def test_no_file_and_no_project_name_is_no_identity(tmp_path: Path):
    assert facility_identity(tmp_path) is None
    assert facility_identity(tmp_path, None) is None
    assert facility_identity(tmp_path, "") is None


def test_the_facility_name_is_the_name_the_file_records(tmp_path: Path):
    _write_facility_file(tmp_path, {"code": "demo", "name": "Demo Lab"})

    assert facility_name(tmp_path, "other-project") == "Demo Lab"


def test_no_file_and_no_project_name_is_no_facility_name(tmp_path: Path):
    assert facility_name(tmp_path, None) == ""


def test_an_absent_file_falls_back_to_the_project_name(tmp_path: Path):
    assert not (tmp_path / "facility.json").exists()

    assert facility_identity(tmp_path, "demo") == {
        "code": "demo",
        "name": "demo",
        "description": None,
    }


def test_an_unreadable_file_is_refused(tmp_path: Path):
    (tmp_path / "facility.json").mkdir()

    with pytest.raises(FacilityFileError, match=r"facility\.json.*cannot be read"):
        facility_identity(tmp_path, "demo")


@pytest.mark.parametrize(
    ("content", "match"),
    [
        pytest.param("{not json", r"facility\.json.*not JSON", id="not-json"),
        pytest.param(
            "[]",
            r"facility\.json is a list, not a JSON object -- rebuild with osprey build",
            id="not-an-object",
        ),
    ],
)
def test_a_file_that_cannot_hold_an_identity_is_refused(tmp_path: Path, content: str, match: str):
    (tmp_path / "facility.json").write_text(content, encoding="utf-8")

    with pytest.raises(FacilityFileError, match=match):
        facility_identity(tmp_path, "demo")


@pytest.mark.foreign_header
def test_a_v3_facility_file_is_refused_naming_the_rebuild(tmp_path: Path):
    path = write_facility_document(
        tmp_path, {"identity": {"code": "demo"}}, schema="osprey.facility.facility/3"
    )

    with pytest.raises(FacilityFileError) as raised:
        facility_identity(tmp_path, "demo")

    assert str(raised.value) == (
        f"{path} is osprey.facility.facility/3; this reader reads "
        "osprey.facility.facility/4 -- rebuild with osprey build"
    )


@pytest.mark.foreign_header
def test_a_facility_file_without_a_header_is_refused_naming_the_rebuild(tmp_path: Path):
    write_facility_document(tmp_path, {"identity": {"code": "demo"}}, schema=None)

    with pytest.raises(
        FacilityFileError, match="without a schema header.*rebuild with osprey build"
    ):
        facility_identity(tmp_path, "demo")


@pytest.mark.foreign_header
def test_the_facility_name_of_a_v3_facility_file_is_refused_naming_the_rebuild(tmp_path: Path):
    write_facility_document(
        tmp_path,
        {"identity": {"code": "demo", "name": "Demo"}},
        schema="osprey.facility.facility/3",
    )

    with pytest.raises(FacilityFileError, match="rebuild with osprey build"):
        facility_name(tmp_path, "demo")


def test_a_file_without_an_identity_code_is_refused(tmp_path: Path):
    _write_facility_file(tmp_path, {"name": "Demo Lab"})

    with pytest.raises(FacilityFileError, match=r"facility\.json.*names no identity code"):
        facility_identity(tmp_path, "demo")


def test_reading_the_identity_leaves_the_facility_build_unimported(tmp_path: Path):
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        "from osprey.utils.facility import facility_identity\n"
        f"facility_identity(Path({str(tmp_path)!r}), 'demo')\n"
        "print('osprey_facility.build' in sys.modules)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True, timeout=120
    )

    assert result.stdout.strip() == "False"


def test_the_facility_file_error_lives_with_the_facility_errors() -> None:
    import osprey.utils.facility as identity_module

    assert issubclass(FacilityFileError, ValueError)
    assert FacilityFileError.__module__ == "osprey_facility.errors"
    assert "FacilityFileError" not in identity_module.__all__


def test_the_facility_sentence_says_the_name_and_the_description(tmp_path: Path):
    _write_facility_file(
        tmp_path,
        {"code": "demo", "name": "Demo Lab", "description": "A test stand\n  with two loops"},
    )

    assert facility_sentence(tmp_path, "other-project") == (
        "The facility is Demo Lab: A test stand with two loops."
    )


def test_the_facility_sentence_keeps_the_descriptions_own_full_stop(tmp_path: Path):
    _write_facility_file(
        tmp_path, {"code": "demo", "name": "Demo Lab", "description": "A demonstration."}
    )

    assert facility_sentence(tmp_path) == "The facility is Demo Lab: A demonstration."


def test_the_facility_sentence_without_a_description_says_the_name(tmp_path: Path):
    _write_facility_file(tmp_path, {"code": "demo", "name": "Demo Lab"})

    assert facility_sentence(tmp_path) == "The facility is Demo Lab."
    assert facility_sentence(tmp_path / "absent", "my-project") == "The facility is my-project."


def test_no_identity_is_no_facility_sentence(tmp_path: Path):
    assert facility_sentence(tmp_path) == ""


def test_an_unreadable_file_is_no_facility_sentence_and_is_logged(tmp_path: Path, caplog):
    (tmp_path / "facility.json").write_text("{not json", encoding="utf-8")

    assert facility_sentence(tmp_path, "demo") == ""
    (said,) = [record.getMessage() for record in caplog.records]
    assert "facility.json" in said and "not JSON" in said


@pytest.mark.foreign_header
def test_a_v3_facility_file_is_no_facility_sentence_and_the_warning_names_the_rebuild(
    tmp_path: Path, caplog
):
    write_facility_document(
        tmp_path,
        {"identity": {"code": "demo", "name": "Demo Lab", "description": "A demonstration."}},
        schema="osprey.facility.facility/3",
    )

    assert facility_sentence(tmp_path, "demo") == ""
    assert "rebuild with osprey build" in caplog.text
