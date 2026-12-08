"""The person-file reader: ``users/<name>.yml`` read as a :class:`PersonDocument`.

A person file holds only ``config:`` (a mapping) and ``skills:`` (a list of
skill names). It is parsed at the pipeline's one parse point with no
retired-spelling normalizer, so a retired or governed spelling reaches the
person-layer rules as written instead of being silently rewritten. Every
refusal names the file as ``users/<name>.yml`` and, where a key is at fault,
the line that spells it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from osprey.cli.build_profile_document import _parse_profile_document, _read_profile_document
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
        "config:\n  approval.tools.channel_write: always\nskills:\n  - epics-basics\n  - logbook\n",
    )
    person = load_person_document(path)
    assert isinstance(person, PersonDocument)
    assert person.path == path
    assert person.name == "alice"
    assert person.raw == {
        "config": {"approval.tools.channel_write": "always"},
        "skills": ["epics-basics", "logbook"],
    }
    assert person.config == {"approval.tools.channel_write": "always"}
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
        "      channel_write: always\n"
        "  approval.tools.logbook_write: skip\n"
        "skills:\n"
        "  - logbook\n",
    )
    person = load_person_document(path)
    assert person.label == "users/alice.yml"
    assert person.source("approval.tools.channel_write") == "users/alice.yml:5"
    assert person.source("approval.tools.logbook_write") == "users/alice.yml:6"
    assert person.field_source("config") == "users/alice.yml:2"
    assert person.field_source("skills") == "users/alice.yml:7"
    # A dotted path the file does not spell falls back to its nearest ancestor.
    assert person.source("approval.tools.unknown_tool") == "users/alice.yml:4"
    assert person.provenance.line_of("approval.tools.channel_write") == 5


# --- no normalizers --------------------------------------------------------


def test_retired_spelling_is_not_rewritten(tmp_path: Path) -> None:
    """A governed spelling reaches the person-layer rules exactly as written."""
    text = "config:\n  approval.tools.channel_write: always\n"
    # The default parse point drops a governed tool's policy...
    assert _parse_profile_document(text, "x") == {"config": {}}
    # ...the person read keeps it, so the person-layer rules can refuse it.
    person = load_person_document(_person(tmp_path, text))
    assert person.raw == {"config": {"approval.tools.channel_write": "always"}}


def test_parse_point_default_is_unchanged(tmp_path: Path) -> None:
    text = "skills:\n"
    assert _parse_profile_document(text, "x") == {"skills": []}
    assert _parse_profile_document(text, "x", normalize=False) == {"skills": None}
    path = tmp_path / "p.yml"
    path.write_text(text, encoding="utf-8")
    assert _read_profile_document(path) == {"skills": []}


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
