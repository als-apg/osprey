"""The name table that answers a record's value field name with the record.

In process, with no server library: the table is a mapping, and the two
lookups the Channel Access server makes on it are ``in`` and ``get``. The
same rule over the wire, on both transports, is in
``tests/va/test_value_field_live.py``.
"""

from __future__ import annotations

import pytest

from osprey.services.virtual_accelerator.serving.record_names import (
    VALUE_FIELD,
    RecordNames,
    serve_value_field_names,
)

RECORD = object()
OTHER = object()


@pytest.fixture
def table() -> RecordNames:
    return RecordNames({"ZZRN:A": RECORD, "ZZRN:B.DESC": OTHER})


class TestTheTwoLookups:
    def test_a_record_is_found_under_its_name_and_its_value_field_name(self, table):
        assert "ZZRN:A" in table and "ZZRN:A.VAL" in table
        assert table.get("ZZRN:A") is RECORD
        assert table.get("ZZRN:A.VAL") is RECORD

    def test_the_answer_under_both_names_is_one_object(self, table):
        assert table.get("ZZRN:A.VAL") is table.get("ZZRN:A")

    @pytest.mark.parametrize(
        "name",
        ["ZZRN:NONE", "ZZRN:NONE.VAL", "ZZRN:A.DESC", "ZZRN:A.VAL.VAL", "ZZRN:A.val", ".VAL"],
    )
    def test_a_name_of_no_record_is_not_found(self, table, name):
        assert name not in table
        assert table.get(name, "none") == "none"

    def test_another_field_stated_as_a_channel_is_itself_only(self, table):
        assert table.get("ZZRN:B.DESC") is OTHER
        assert "ZZRN:B" not in table and "ZZRN:B.VAL" not in table

    def test_a_name_that_is_no_text_is_not_found(self, table):
        assert 7 not in table


class TestTheTableHoldsOneEntryPerRecord:
    def test_the_value_field_name_is_no_entry(self, table):
        assert sorted(table) == ["ZZRN:A", "ZZRN:B.DESC"]
        assert len(table) == 2
        with pytest.raises(KeyError):
            table["ZZRN:A.VAL"]

    def test_a_dropped_record_answers_under_neither_name(self, table):
        assert table.pop("ZZRN:A", None) is RECORD
        assert "ZZRN:A" not in table and "ZZRN:A.VAL" not in table
        assert table.get("ZZRN:A.VAL") is None

    def test_a_rebuilt_record_answers_under_both_names_again(self, table):
        table.pop("ZZRN:A")
        rebuilt = object()
        table["ZZRN:A"] = rebuilt
        assert table.get("ZZRN:A.VAL") is rebuilt

    def test_an_entry_of_that_very_name_wins(self, table):
        own = object()
        table["ZZRN:A.VAL"] = own
        assert table.get("ZZRN:A.VAL") is own
        assert table.get("ZZRN:A") is RECORD


def test_the_field_name_is_the_value_field():
    assert VALUE_FIELD == ".VAL"


def test_without_the_server_library_there_is_nothing_to_do():
    """Never imported here where it is installed: the server library's extension
    drops the client beside it; the live module holds the swap there."""
    import importlib.util

    if importlib.util.find_spec("pcaspy") is None:
        serve_value_field_names()
