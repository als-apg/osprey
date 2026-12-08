"""The person-file reader: ``users/<name>.yml`` read as a :class:`PersonDocument`.

A person file holds only ``config:`` (a mapping) and ``skills:`` (a list of
skill names). It is parsed at the pipeline's one parse point, so a retired or
framework-governed spelling is refused there in the words every profile file
meets. Every
refusal names the file as ``users/<name>.yml`` and, where a key is at fault,
the line that spells it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from osprey.cli.build_profile_document import (
    RetiredSpellingError,
    _parse_profile_document,
    _read_profile_document,
)
from osprey.cli.build_profile_load import PERSON_KEYS, PersonDocument, load_person_document
from osprey_connectors.errors import BuildProfileError

FIXTURE = Path(__file__).parent / "fixtures" / "person_layer"


def _person(tmp_path: Path, text: str, name: str = "alice") -> Path:
    """The fixture deployment copied under *tmp_path*, with ``users/<name>.yml`` = *text*."""
    root = tmp_path / "deployment"
    shutil.copytree(FIXTURE, root)
    users = root / "users"
    users.mkdir(exist_ok=True)
    path = users / f"{name}.yml"
    path.write_text(text, encoding="utf-8")
    return path


# --- accepted documents ----------------------------------------------------


def test_reads_config_and_skills(tmp_path: Path) -> None:
    path = _person(
        tmp_path,
        "config:\n  approval.tools.channel_read: always\nskills:\n  - epics-basics\n  - logbook\n",
    )
    person = load_person_document(path)
    assert isinstance(person, PersonDocument)
    assert person.path == path
    assert person.name == "alice"
    assert person.raw == {
        "config": {"approval.tools.channel_read": "always"},
        "skills": ["epics-basics", "logbook"],
    }
    assert person.config == {"approval.tools.channel_read": "always"}
    assert person.skills == ("epics-basics", "logbook")


def test_legal_keys_are_config_and_skills() -> None:
    assert PERSON_KEYS == frozenset({"config", "skills"})


@pytest.mark.parametrize("text", ["", "# nothing set yet\n", "{}\n"])
def test_empty_file_is_an_empty_person(tmp_path: Path, text: str) -> None:
    person = load_person_document(_person(tmp_path, text))
    assert person.raw == {}
    assert person.config == {}
    assert person.skills == ()


def test_keys_with_nothing_under_them_read_as_empty(tmp_path: Path) -> None:
    person = load_person_document(_person(tmp_path, "config:\nskills:\n"))
    assert person.config == {}
    assert person.skills == ()


def test_only_config_or_only_skills(tmp_path: Path) -> None:
    only_skills = load_person_document(_person(tmp_path, "skills: [logbook]\n", name="bob"))
    assert only_skills.config == {}
    assert only_skills.skills == ("logbook",)
    only_config = load_person_document(_person(tmp_path / "b", "config: {a.b: 1}\n"))
    assert only_config.config == {"a.b": 1}
    assert only_config.skills == ()


# --- provenance ------------------------------------------------------------


def test_provenance_labels_name_file_and_line(tmp_path: Path) -> None:
    path = _person(
        tmp_path,
        "# alice's own choices\n"
        "config:\n"
        "  approval:\n"
        "    tools:\n"
        "      channel_read: always\n"
        "  approval.tools.logbook_write: skip\n"
        "skills:\n"
        "  - logbook\n",
    )
    person = load_person_document(path)
    assert person.label == "users/alice.yml"
    assert person.source("approval.tools.channel_read") == "users/alice.yml:5"
    assert person.source("approval.tools.logbook_write") == "users/alice.yml:6"
    assert person.field_source("config") == "users/alice.yml:2"
    assert person.field_source("skills") == "users/alice.yml:7"
    # A dotted path the file does not spell falls back to its nearest ancestor.
    assert person.source("approval.tools.unknown_tool") == "users/alice.yml:4"
    assert person.provenance.line_of("approval.tools.channel_read") == 5


# --- the one parse point --------------------------------------------------


def test_a_governed_policy_is_refused_at_the_parse_point(tmp_path: Path) -> None:
    """A person file meets the retired-spelling refusal every profile file meets."""
    path = _person(tmp_path, "config:\n  approval.tools.channel_write: always\n")
    with pytest.raises(RetiredSpellingError) as exc:
        load_person_document(path)
    assert str(exc.value) == (
        "users/alice.yml: `approval.tools.channel_write` is retired; the write switch's "
        "slider on the control-target chip (off / asked / allowed) decides whether a "
        "governed write asks, so a per-tool policy for it is not read. Run "
        "`osprey init --revalidate` to drop it."
    )


def test_a_retired_write_key_is_refused_at_the_parse_point(tmp_path: Path) -> None:
    path = _person(tmp_path, "config:\n  control_system:\n    writes_enabled: true\n")
    with pytest.raises(RetiredSpellingError, match="control_system.writes_enabled"):
        load_person_document(path)


def test_the_person_read_normalizes_as_the_parse_point_does(tmp_path: Path) -> None:
    text = "skills:\n"
    assert _parse_profile_document(text, "x") == {"skills": []}
    path = tmp_path / "p.yml"
    path.write_text(text, encoding="utf-8")
    assert _read_profile_document(path) == {"skills": []}
    assert load_person_document(_person(tmp_path, text)).skills == ()


# --- refusals --------------------------------------------------------------


def test_unknown_top_level_key_refused_with_file_and_line(tmp_path: Path) -> None:
    path = _person(tmp_path, "config: {}\nskils:\n  - logbook\nextends: hello-world\n")
    with pytest.raises(BuildProfileError) as exc:
        load_person_document(path)
    message = str(exc.value)
    assert "users/alice.yml:2" in message
    assert "'skils'" in message and "did you mean 'skills'?" in message
    assert "users/alice.yml:4" in message
    assert "'extends'" in message
    assert "config, skills" in message


def test_non_mapping_document_refused(tmp_path: Path) -> None:
    path = _person(tmp_path, "- logbook\n")
    with pytest.raises(BuildProfileError, match=r"users/alice\.yml must be a YAML mapping"):
        load_person_document(path)


@pytest.mark.parametrize(
    "text",
    ["skills: logbook\n", "skills: {logbook: true}\n"],
)
def test_skills_not_a_list_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(BuildProfileError, match=r"users/alice\.yml:1: `skills:` must be a list"):
        load_person_document(_person(tmp_path, text))


@pytest.mark.parametrize("entry", ["42", "{name: logbook}", "''", "null"])
def test_skill_entry_not_a_name_refused(tmp_path: Path, entry: str) -> None:
    text = f"config: {{}}\nskills:\n  - logbook\n  - {entry}\n"
    with pytest.raises(BuildProfileError, match=r"users/alice\.yml:2: `skills:` entry 2"):
        load_person_document(_person(tmp_path, text))


@pytest.mark.parametrize("text", ["config: [a, b]\n", "config: always\n"])
def test_config_not_a_mapping_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(BuildProfileError, match=r"users/alice\.yml:1: `config:` must be a mapping"):
        load_person_document(_person(tmp_path, text))


def test_invalid_yaml_names_the_person_file(tmp_path: Path) -> None:
    with pytest.raises(BuildProfileError, match=r"Invalid YAML in users/alice\.yml"):
        load_person_document(_person(tmp_path, "config: [unclosed\n"))


def test_path_that_is_not_a_person_file_refused(tmp_path: Path) -> None:
    stray = tmp_path / "users" / "alice.yml"
    stray.parent.mkdir()
    stray.write_text("config: {}\n", encoding="utf-8")
    with pytest.raises(BuildProfileError, match="is not a person file"):
        load_person_document(stray)
