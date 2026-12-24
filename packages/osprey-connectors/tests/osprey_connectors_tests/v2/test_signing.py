"""``osprey_connectors.v2.signing``."""

from __future__ import annotations

from pathlib import Path

import pytest

from osprey_connectors.v2.record import Record
from osprey_connectors.v2.signing import SigningKey


class Fruit(Record):
    name: str


class Tree(Record):
    name: str


def test_what_was_signed_is_read_with_the_signers_key_alone() -> None:
    key = SigningKey()
    signed = key.sign(Fruit(name="fig"))
    assert signed.open(Fruit, key.public) == Fruit(name="fig")
    with pytest.raises(ValueError, match="signature on the Fruit is wrong"):
        signed.open(Fruit, SigningKey().public)


def test_a_changed_text_is_refused() -> None:
    key = SigningKey()
    signed = key.sign(Fruit(name="fig"))
    changed = signed.model_copy(update={"text": signed.text.replace("fig", "oak")})
    with pytest.raises(ValueError, match="wrong"):
        changed.open(Fruit, key.public)


def test_one_kind_of_record_does_not_pass_for_another_of_the_same_fields() -> None:
    key = SigningKey()
    with pytest.raises(ValueError, match="signature on the Tree is wrong"):
        key.sign(Fruit(name="fig")).open(Tree, key.public)


def test_a_file_keeps_the_key_for_its_owner(tmp_path: Path) -> None:
    path = tmp_path / "key"
    first = SigningKey(path)
    assert path.stat().st_mode & 0o777 == 0o600
    assert SigningKey(path).public == first.public
    assert list(tmp_path.iterdir()) == [path]


def test_a_key_others_can_read_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "key"
    SigningKey(path)
    path.chmod(0o640)
    with pytest.raises(ValueError, match="can be read by others"):
        SigningKey(path)


def test_a_file_without_a_key_is_refused_and_not_quoted(tmp_path: Path) -> None:
    path = tmp_path / "key"
    path.write_text("a password")
    path.chmod(0o600)
    with pytest.raises(ValueError, match="does not hold a key") as error:
        SigningKey(path)
    assert "password" not in str(error.value)
