"""The state record's two forms, read and written without MATLAB.

:mod:`osprey_facility.layers.mml.state` states the whole form (a typed record of
one struct) and the chain form (each part once, unchanged parts as the base's).
These tests hold the reader to the writer: a chain read back is the whole record
of the same state, a whole record without a left-out part is the bytes the
recorder wrote before parts could be left out, and every malformed marker or base
is refused with its place named.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from osprey_facility.layers.mml import record, state
from osprey_facility.layers.mml.record import Cell, Credential, RecordError, char, numeric
from osprey_facility.layers.mml.state import Omission

#: The whole state record the recorder wrote before parts could be left out.
OLD_WHOLE = Path(__file__).resolve().parent / "fixtures" / "mml_state" / "state.json"

SESSION = record.scalar_struct(
    {
        "mode": char("m"),
        "OperationalMode": numeric(np.zeros((0, 0))),
        "date": char("2026-01-02T03:04:05Z"),
    }
)


def _ao(scale: float) -> record.Struct:
    return record.scalar_struct(
        {"QF": record.scalar_struct({"Range": numeric([0.0, scale]), "Name": char("QF")})}
    )


RING = Cell(
    (2, 1),
    (record.scalar_struct({"FamName": char("D")}), record.scalar_struct({"FamName": char("Q")})),
)


def parts(scale: float = 200.0, count: int = 7, extra: bool = False) -> dict[str, record.Value]:
    """A state: AO and THERING each held twice, as a Middle Layer holds them."""
    out: dict[str, record.Value] = {
        "AO": _ao(scale),
        "AD": record.scalar_struct({"Energy": numeric(1.9)}),
        "THERING": RING,
        "globals.COUNT": numeric(np.int32(count)),
        "globals.THERING": RING,
        "appdata.AcceleratorObjects": _ao(scale),
        "appdata.Token": Credential("site-a"),
    }
    if extra:
        out["appdata.Zextra"] = char("added")
    return out


LEFT_OUT = Omission(
    "appdata.Figure", "matlab.ui.Figure", ".appdata.Figure.Handle", "mml_record:class"
)


def write(folder: Path, name: str, data: bytes) -> Path:
    path = folder / name
    path.write_bytes(data)
    return path


class TestTheWholeForm:
    def test_a_record_written_before_omissions_reads_and_writes_back_byte_for_byte(self):
        data = OLD_WHOLE.read_bytes()
        read = state.read_state(OLD_WHOLE)
        assert record.dumps(read.value) == data
        assert state.dumps_whole(read.session, read.parts) == data
        assert read.omitted == ()

    def test_the_parts_are_in_record_order(self):
        read = state.read_state(OLD_WHOLE)
        assert list(read.parts) == [
            "AO", "AD", "THERING",
            "globals.GLOBAL_COUNT", "globals.GLOBAL_TOKEN", "globals.THERING",
            "appdata.AcceleratorData", "appdata.AcceleratorObjects", "appdata.SyntheticCharMap",
            "appdata.SyntheticMap", "appdata.SyntheticSettings",
        ]  # fmt: skip

    def test_a_left_out_part_is_named_last_and_has_no_field(self):
        p = parts()
        del p["AD"]
        value = state._whole_value(
            SESSION, p, [LEFT_OUT, Omission("AD", "table", ".AD.t", "mml_record:class")]
        )
        assert value.fields == ("session", "AO", "THERING", "globals", "appdata", "omitted")
        omitted = value["omitted"]
        assert omitted.size == (1, 2)
        assert omitted.fields == ("part", "class", "path", "identifier")
        read = state.loads_state(state.dumps_whole(SESSION, p, [LEFT_OUT]))
        assert read.omitted == (LEFT_OUT,)
        assert "AD" not in read.parts

    def test_no_omitted_field_without_a_left_out_part(self):
        assert "omitted" not in state._whole_value(SESSION, parts()).fields

    def test_a_struct_of_other_fields_is_no_state_record(self):
        with pytest.raises(RecordError, match="fields"):
            state.loads_state(record.dumps(record.scalar_struct({"session": SESSION})))


class TestTheChainForm:
    def test_each_part_is_written_once(self):
        marked = state.delta(parts(), None)
        assert marked["appdata.AcceleratorObjects"] == state.Same("AO")
        assert marked["globals.THERING"] == state.Same("THERING")
        assert marked["AO"] == _ao(200.0)
        doc = json.loads(state.dumps_chain(SESSION, marked))
        assert doc["record"] == state._CHAIN_FORMAT
        assert "base" not in doc and "omitted" not in doc
        assert doc["parts"]["appdata"]["AcceleratorObjects"] == {"$same": "AO"}

    def test_the_bytes_are_canonical(self):
        data = state.dumps_chain(SESSION, state.delta(parts(), None), [LEFT_OUT])
        doc = json.loads(data)
        assert (
            data == (json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=True) + "\n").encode()
        )

    def test_a_chain_rebuilds_the_whole_record_of_every_call(self, tmp_path):
        states = [parts(), parts(count=8), parts(scale=300.0, count=8, extra=True), parts(count=8)]
        omitted = [(), (LEFT_OUT,), (LEFT_OUT,), ()]
        previous = None
        for k, (p, o) in enumerate(zip(states, omitted, strict=True)):
            base = None if previous is None else f"{k - 1:04d}-state.json"
            marked = state.delta(p, previous)
            write(tmp_path, f"{k:04d}-state.json", state.dumps_chain(SESSION, marked, o, base))
            previous = state.State(SESSION, p, o)
        cache: dict[Path, state.State] = {}
        for k, (p, o) in enumerate(zip(states, omitted, strict=True)):
            read = state.read_state(tmp_path / f"{k:04d}-state.json", cache)
            assert read.value == state._whole_value(SESSION, p, o)
            assert record.dumps(read.value) == state.dumps_whole(SESSION, p, o)

    def test_a_delta_writes_only_what_changed(self, tmp_path):
        first = state.State(SESSION, parts(), ())
        marked = state.delta(parts(scale=300.0), first)
        assert marked["AO"] == _ao(300.0)
        assert marked["appdata.AcceleratorObjects"] == state.Same("AO")
        assert all(
            isinstance(marked[n], state.Base)
            for n in marked
            if n not in ("AO", "appdata.AcceleratorObjects")
        )
        write(tmp_path, "0000-state.json", state.dumps_chain(SESSION, state.delta(parts(), None)))
        write(
            tmp_path, "0001-state.json", state.dumps_chain(SESSION, marked, base="0000-state.json")
        )
        read = state.read_state(tmp_path / "0001-state.json")
        assert read.fresh == {"session", "AO", "appdata.AcceleratorObjects"}

    def test_a_part_that_is_gone_has_no_part(self, tmp_path):
        write(
            tmp_path,
            "0000-state.json",
            state.dumps_chain(SESSION, state.delta(parts(extra=True), None)),
        )
        later = parts()
        marked = state.delta(later, state.read_state(tmp_path / "0000-state.json"))
        write(
            tmp_path, "0001-state.json", state.dumps_chain(SESSION, marked, base="0000-state.json")
        )
        assert "appdata.Zextra" not in state.read_state(tmp_path / "0001-state.json").parts

    def test_a_same_may_name_a_part_written_as_the_base(self, tmp_path):
        first = parts()
        write(tmp_path, "0000-state.json", state.dumps_chain(SESSION, state.delta(first, None)))
        later = dict(first)
        later["appdata.Copy"] = later["AD"]
        marked = state.delta(later, state.read_state(tmp_path / "0000-state.json"))
        assert marked["AD"] == state.Base() and marked["appdata.Copy"] == state.Same("AD")
        write(
            tmp_path, "0001-state.json", state.dumps_chain(SESSION, marked, base="0000-state.json")
        )
        assert state.read_state(tmp_path / "0001-state.json").parts["appdata.Copy"] == first["AD"]

    def test_the_base_may_be_a_whole_record(self, tmp_path):
        write(tmp_path, "start.json", state.dumps_whole(SESSION, parts()))
        base = state.read_state(tmp_path / "start.json")
        marked = state.delta(parts(count=9), base)
        write(tmp_path, "0000-state.json", state.dumps_chain(SESSION, marked, base="start.json"))
        assert state.read_state(tmp_path / "0000-state.json").value == state._whole_value(
            SESSION, parts(count=9)
        )

    def test_a_long_chain_is_read_without_recursion(self, tmp_path):
        write(tmp_path, "0000-state.json", state.dumps_chain(SESSION, state.delta(parts(), None)))
        first = state.read_state(tmp_path / "0000-state.json")
        same = state.dumps_chain(SESSION, state.delta(parts(), first), base="")
        for k in range(1, 1500):
            data = same.replace(b'"base": ""', f'"base": "{k - 1:04d}-state.json"'.encode())
            write(tmp_path, f"{k:04d}-state.json", data)
        assert state.read_state(tmp_path / "1499-state.json").value == first.value


def _chain(parts_doc: dict, **extra) -> bytes:
    doc = {"record": state._CHAIN_FORMAT, "parts": parts_doc, **extra}
    return json.dumps(doc).encode()


def _parts(**top) -> dict:
    return {"session": record.to_entry(SESSION), "globals": {}, "appdata": {}, **top}


class TestRefusals:
    @pytest.mark.parametrize(
        ("chain", "match"),
        [
            pytest.param(
                _chain(_parts(AO={"$base": True}), base="0000-state.json"),
                "read it with its base",
                id="a_base_marker_read_without_the_base_it_names",
            ),
            pytest.param(
                _chain(_parts(AO={"$base": True})),
                "the base has no part AO",
                id="a_base_marker_with_no_base",
            ),
            pytest.param(
                _chain(_parts(AO={"$same": "AD"}, AD=record.to_entry(numeric(1.0)))),
                "no earlier written part",
                id="a_same_of_a_later_part",
            ),
            pytest.param(
                _chain(
                    _parts(
                        AO=record.to_entry(numeric(1.0)),
                        AD={"$same": "AO"},
                        globals={"X": {"$same": "AD"}},
                    )
                ),
                "no earlier written part",
                id="a_same_of_a_same",
            ),
            pytest.param(
                _chain(_parts(AO={"$base": True, "class": "double"})),
                "exactly",
                id="a_marker_with_another_key",
            ),
            pytest.param(_chain(_parts(AO={"$same": 3})), "exactly", id="a_same_that_is_no_name"),
            pytest.param(
                _chain(_parts(Other=record.to_entry(numeric(1.0)))),
                "parts has the keys",
                id="an_unknown_part",
            ),
            pytest.param(
                _chain(_parts(), extra=1), "base and omitted only", id="an_unknown_top_level_key"
            ),
        ],
    )
    def test_a_malformed_chain_is_refused(self, chain, match):
        with pytest.raises(RecordError, match=match):
            state.loads_state(chain)

    def test_the_session_is_always_written(self):
        doc = _parts()
        doc["session"] = {"$base": True}
        base = state.State(SESSION, {})
        with pytest.raises(RecordError, match="session is always written"):
            state.loads_state(_chain(doc, base="x"), base)

    def test_the_writer_refuses_what_the_reader_would(self):
        with pytest.raises(RecordError, match="needs a base"):
            state.dumps_chain(SESSION, {"AO": state.Base()})
        with pytest.raises(RecordError, match="no earlier written part"):
            state.dumps_chain(SESSION, {"AO": state.Same("AD"), "AD": numeric(1.0)})
        with pytest.raises(RecordError, match="not a part name"):
            state.dumps_chain(SESSION, {"other.X": numeric(1.0)})

    @pytest.mark.parametrize("name", ["../0000-state.json", "sub/0000-state.json", "..", ""])
    def test_the_base_is_a_file_of_the_same_folder(self, tmp_path, name):
        write(tmp_path, "0001-state.json", _chain(_parts(), base=name))
        with pytest.raises(RecordError, match="not a file name in the record's folder"):
            state.read_state(tmp_path / "0001-state.json")

    def test_a_loop_is_refused(self, tmp_path):
        write(tmp_path, "a.json", _chain(_parts(), base="b.json"))
        write(tmp_path, "b.json", _chain(_parts(), base="a.json"))
        with pytest.raises(RecordError, match="loops"):
            state.read_state(tmp_path / "a.json")

    def test_a_missing_base_names_the_file(self, tmp_path):
        write(tmp_path, "0001-state.json", _chain(_parts(), base="0000-state.json"))
        with pytest.raises(RecordError, match="0000-state.json: cannot read"):
            state.read_state(tmp_path / "0001-state.json")

    def test_another_format_is_refused(self):
        with pytest.raises(RecordError, match="is not osprey-mml-record/1 or"):
            state.loads_state(json.dumps({"record": "other/1"}))
