"""The archive's size rule for waveforms: the limit, the two modes, the reduction.

``va_archiver.waveform_max_elements`` is the most elements a waveform may have
to be archived as it is, and ``va_archiver.waveform_oversize`` says what
happens to a larger one: ``omit`` leaves the channel out, ``downsample`` stores
it as block means. The rule is :meth:`SeedKnobs.stored_waveform`, the seed
applies it, and a reduced trace states its reduction in its document.
"""

from __future__ import annotations

import json
import logging
import tracemalloc
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pytest

from osprey_connectors.archiver._field_names import field_name
from osprey_connectors.simulation import archive as archive_module
from osprey_connectors.simulation.archive import (
    DATE_FIELD,
    EXPIRE_FIELD,
    REDUCTION_FIELD,
    SeedKnobs,
    SeedState,
    StoredWaveform,
    _write_manifest,
    build,
    compare_fingerprint,
    seed_base,
    seed_fingerprint,
    waveform_collection,
    waveform_document,
)
from osprey_connectors.simulation.view import SEEDS_FILE, VARIABLES_FILE
from tests._simulator_view import write_texture_view
from tests.simulation.conftest import StubCollection

T0 = datetime(2026, 3, 14, 9, 26, 0, tzinfo=UTC)

#: A day of history with a trace every ten minutes.
SMALL = {"retention_days": 1, "hot_span_hours": 1, "hot_cadence_sec": 600, "tail_cadence_sec": 600}
#: The instants of that day a trace is stored at.
INSTANTS = 144

IMAGE = "CAM:image"
LINE = "dev/screen/profile"
FRAME_SHAPE = [1038, 1390]


def _knobs(**rule: Any) -> SeedKnobs:
    return SeedKnobs(**SMALL, **rule)


def _downsample(limit: int) -> SeedKnobs:
    return _knobs(waveform_max_elements=limit, waveform_oversize="downsample")


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def test_the_defaults_are_those_of_the_profile_block():
    from osprey.cli.build_profile_archiver import (
        WAVEFORM_MAX_ELEMENTS_CEILING,
        WAVEFORM_OVERSIZE_MODES,
        VAArchiverConfig,
    )

    block, knobs = VAArchiverConfig(), SeedKnobs()

    assert knobs.waveform_max_elements == block.waveform_max_elements == 500_000
    assert knobs.waveform_oversize == block.waveform_oversize == "omit"
    assert WAVEFORM_OVERSIZE_MODES == archive_module._OVERSIZE_MODES
    assert WAVEFORM_MAX_ELEMENTS_CEILING == archive_module._MAX_STORED_ELEMENTS


@pytest.mark.parametrize("mode", ["omit", "downsample"])
def test_a_waveform_at_the_limit_is_stored_whole_in_either_mode(mode):
    knobs = _knobs(waveform_max_elements=24, waveform_oversize=mode)

    stored = knobs.stored_waveform(IMAGE, [4, 6])

    assert stored == StoredWaveform((4, 6), (1, 1))
    assert not stored.reduced
    assert stored.stored_shape == (4, 6)
    assert knobs.waveform_note(IMAGE, [4, 6]) is None


def test_one_element_above_the_limit_is_left_out_by_default():
    knobs = _knobs(waveform_max_elements=23)

    assert knobs.waveform_oversize == "omit"
    assert knobs.stored_waveform(IMAGE, [4, 6]) is None


def test_one_element_above_the_limit_is_reduced_on_request():
    stored = _downsample(23).stored_waveform(IMAGE, [4, 6])

    assert stored == StoredWaveform((4, 6), (2, 2))
    assert stored.reduced
    assert stored.stored_shape == (2, 3)


@pytest.mark.parametrize(
    ("shape", "limit", "factors", "stored_shape"),
    [
        (FRAME_SHAPE, 500_000, (2, 2), (519, 695)),
        (FRAME_SHAPE, 16_000, (10, 10), (104, 139)),
        ([10], 4, (3,), (4,)),
        ([3, 5], 6, (2, 2), (2, 3)),
        # A factor is never longer than its axis.
        ([2, 100], 10, (2, 10), (1, 10)),
        ([2, 3, 4], 4, (2, 2, 2), (1, 2, 2)),
        ([7], 1, (7,), (1,)),
    ],
)
def test_the_factor_is_the_smallest_that_fits_the_limit(shape, limit, factors, stored_shape):
    stored = _downsample(limit).stored_waveform(IMAGE, shape)

    assert stored.factors == factors
    assert stored.stored_shape == stored_shape
    assert np.prod(stored_shape) <= limit
    # One factor less on every axis would not fit.
    smaller = StoredWaveform(tuple(shape), tuple(max(1, f - 1) for f in factors))
    assert smaller.factors == factors or np.prod(smaller.stored_shape) > limit


def test_a_one_axis_waveform_is_block_means_and_the_remainder_is_a_shorter_block():
    stored = _downsample(4).stored_waveform(LINE, [10])

    kept = stored.reduce(np.arange(10))

    # Blocks 0-2, 3-5, 6-8 and the remainder, 9 alone.
    assert kept.tolist() == [1.0, 4.0, 7.0, 9.0]
    assert kept.dtype == np.float64


def test_an_image_is_block_means_per_axis_with_a_remainder_row_and_column():
    stored = _downsample(6).stored_waveform(IMAGE, [3, 5])
    image = np.arange(15).reshape(3, 5)

    kept = stored.reduce(image.reshape(-1)).reshape(stored.stored_shape)

    # Rows {0, 1} and {2}; columns {0, 1}, {2, 3} and {4}.
    assert kept.tolist() == [
        [image[0:2, 0:2].mean(), image[0:2, 2:4].mean(), image[0:2, 4:5].mean()],
        [image[2:3, 0:2].mean(), image[2:3, 2:4].mean(), image[2:3, 4:5].mean()],
    ]
    assert kept.tolist() == [[3.0, 5.0, 6.5], [10.5, 12.5, 14.0]]


def test_every_element_counts_once_so_the_weighted_mean_is_the_trace_s_mean():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 4096, size=(37, 53), dtype=np.uint16)
    stored = _downsample(100).stored_waveform(IMAGE, [37, 53])

    kept = stored.reduce(frame.reshape(-1)).reshape(stored.stored_shape)

    rows = np.minimum(np.arange(0, 37, stored.factors[0]) + stored.factors[0], 37) - np.arange(
        0, 37, stored.factors[0]
    )
    columns = np.minimum(np.arange(0, 53, stored.factors[1]) + stored.factors[1], 53) - np.arange(
        0, 53, stored.factors[1]
    )
    assert float((kept * np.outer(rows, columns)).sum()) == pytest.approx(float(frame.sum()))


def test_the_mean_of_integers_is_a_float_and_is_not_rounded():
    stored = _downsample(1).stored_waveform(LINE, [2])

    kept = stored.reduce(np.array([65535, 65534], dtype=np.uint16))

    assert kept.tolist() == [65534.5]


def test_a_block_holding_a_nan_has_a_nan_mean():
    stored = _downsample(2).stored_waveform(LINE, [4])

    kept = stored.reduce(np.array([1.0, np.nan, 3.0, 5.0]))

    assert np.isnan(kept[0])
    assert kept[1] == 4.0


def test_a_trace_that_does_not_fill_the_shape_is_refused():
    stored = _downsample(4).stored_waveform(LINE, [10])

    with pytest.raises(ValueError, match=r"9 elements does not fill the shape \[10\]"):
        stored.reduce(np.arange(9))


def test_the_metadata_is_what_a_reader_needs():
    stored = _downsample(500_000).stored_waveform(IMAGE, FRAME_SHAPE)

    assert stored.metadata() == {
        "shape": [1038, 1390],
        "stored_shape": [519, 695],
        "factors": [2, 2],
        "values": "mean",
    }


def test_the_note_names_the_channel_its_size_the_limit_and_the_factors():
    left_out = SeedKnobs().waveform_note(IMAGE, FRAME_SHAPE)
    reduced = _downsample(500_000).waveform_note(IMAGE, FRAME_SHAPE)

    for note in (left_out, reduced):
        assert IMAGE in note
        assert "1,442,820 elements" in note
        assert "[1038, 1390]" in note
        assert "va_archiver.waveform_max_elements (500,000)" in note
    assert "left out of the archive" in left_out
    assert "factors [2, 2]" in reduced
    assert "stored shape [519, 695]" in reduced
    assert "360,705 elements" in reduced


@pytest.mark.parametrize("shape", [[], [0], [4, -1], [2.5]])
def test_a_shape_that_is_no_list_of_positive_ints_is_refused_with_the_channel(shape):
    with pytest.raises(ValueError, match=IMAGE):
        SeedKnobs().stored_waveform(IMAGE, shape)


# ---------------------------------------------------------------------------
# The knobs
# ---------------------------------------------------------------------------


def test_from_config_reads_both_keys():
    config = {"va_archiver": {"waveform_max_elements": 16_000, "waveform_oversize": "downsample"}}

    knobs = SeedKnobs.from_config(config)

    assert knobs.waveform_max_elements == 16_000
    assert knobs.waveform_oversize == "downsample"


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"waveform_max_elements": 0}, "waveform_max_elements must be >= 1"),
        ({"waveform_max_elements": 1_000_001}, "one document of the store holds"),
        ({"waveform_max_elements": "many"}, "must be an integer"),
        ({"waveform_oversize": "crop"}, r"must be one of \['omit', 'downsample'\]"),
    ],
)
def test_a_rule_the_store_cannot_honour_is_refused(block, message):
    with pytest.raises(ValueError, match=message):
        SeedKnobs.from_config({"va_archiver": block})


def test_the_largest_limit_fits_one_document_of_the_store():
    """A trace is an array of doubles; the store refuses a document above 16 MiB."""
    bson = pytest.importorskip("bson")
    ceiling = archive_module._MAX_STORED_ELEMENTS
    stored = _knobs(waveform_max_elements=ceiling).stored_waveform(LINE, [ceiling])

    document = waveform_document(
        "a" * 200, T0, np.full(ceiling, 1.5), expire_at=T0, stored=stored
    ) | {REDUCTION_FIELD: StoredWaveform((2000, 2000), (2, 2)).metadata()}

    assert len(bson.encode(document)) < 16 * 2**20


def test_knobs_that_skipped_validation_cannot_store_more_than_a_document_holds():
    knobs = SeedKnobs(waveform_max_elements=2_000_000)

    with pytest.raises(ValueError, match=rf"{IMAGE} would be archived as 1,442,820 elements"):
        knobs.stored_waveform(IMAGE, FRAME_SHAPE)


# ---------------------------------------------------------------------------
# The fingerprint
# ---------------------------------------------------------------------------


def test_a_store_seeded_before_the_rule_still_matches_at_the_defaults():
    collection = StubCollection()
    before = {
        key: value
        for key, value in seed_fingerprint(SeedKnobs(), [IMAGE], compression="zstd").items()
        if not key.startswith("waveform_")
    }
    _write_manifest(collection, before, generated_until=T0)

    now = seed_fingerprint(SeedKnobs(), [IMAGE], compression="zstd")

    assert compare_fingerprint(collection, now).state is SeedState.MATCH


@pytest.mark.parametrize(
    "rule", [{"waveform_max_elements": 16_000}, {"waveform_oversize": "downsample"}]
)
def test_a_moved_rule_reseeds_and_so_does_moving_it_back(rule):
    collection = StubCollection()
    default = seed_fingerprint(SeedKnobs(), [IMAGE], compression="zstd")
    moved = seed_fingerprint(SeedKnobs(**rule), [IMAGE], compression="zstd")

    _write_manifest(collection, default, generated_until=T0)
    assert compare_fingerprint(collection, moved).state is SeedState.MISMATCH

    _write_manifest(collection, moved, generated_until=T0)
    comparison = compare_fingerprint(collection, default)
    assert comparison.state is SeedState.MISMATCH
    assert {key for key, _, _ in comparison.differences} == set(rule)


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


def test_a_reduced_document_states_its_reduction_and_a_whole_one_states_none():
    whole = _downsample(10).stored_waveform(LINE, [10])
    reduced = _downsample(4).stored_waveform(LINE, [10])
    values = np.arange(10, dtype=np.int32)

    kept_whole = waveform_document(LINE, T0, values, expire_at=T0, stored=whole)
    kept_reduced = waveform_document(LINE, T0, values, expire_at=T0, stored=reduced)

    assert kept_whole == waveform_document(LINE, T0, values, expire_at=T0)
    assert REDUCTION_FIELD not in kept_whole
    assert kept_reduced == {
        DATE_FIELD: T0,
        field_name(LINE): [1.0, 4.0, 7.0, 9.0],
        EXPIRE_FIELD: T0,
        REDUCTION_FIELD: {"shape": [10], "stored_shape": [4], "factors": [3], "values": "mean"},
    }
    assert all(type(value) is float for value in kept_reduced[field_name(LINE)])


def test_a_document_of_the_wrong_length_names_its_channel():
    reduced = _downsample(4).stored_waveform(LINE, [10])

    with pytest.raises(ValueError, match=LINE):
        waveform_document(LINE, T0, np.arange(8), expire_at=T0, stored=reduced)


# ---------------------------------------------------------------------------
# The seed
# ---------------------------------------------------------------------------


def _view(render, waveforms: dict[str, tuple[list[int], str, Any]]):
    """A texture view of one scalar and ``waveforms``: address -> shape, element type, seed."""
    channels: dict[str, dict[str, Any]] = {"T:RB": {"nominal": 5.0}}
    channels.update({address: {"value_type": "waveform"} for address in waveforms})
    view = write_texture_view(render, channels)
    variables = json.loads((view / VARIABLES_FILE).read_text())
    seeds = json.loads((view / SEEDS_FILE).read_text())
    for record in variables["channels"]:
        if record["address"] in waveforms:
            shape, element_type, seed = waveforms[record["address"]]
            record["shape"] = shape
            if element_type != "float64":
                record["element_type"] = element_type
            if isinstance(seed, np.ndarray):
                (view / "arrays").mkdir(exist_ok=True)
                named = f"arrays/{len(list((view / 'arrays').iterdir())):016x}.npy"
                np.save(view / named, seed)
                seeds["seeds"][record["address"]] = {"nominal_array": named}
                seeds["schema"] = "osprey.facility.seeds/3"
            else:
                seeds["seeds"][record["address"]] = {"nominal": seed}
    (view / VARIABLES_FILE).write_text(json.dumps(variables))
    (view / SEEDS_FILE).write_text(json.dumps(seeds))
    return view


@pytest.fixture(scope="module")
def small_archive(tmp_path_factory):
    """An image of [3, 5] counting up from zero and a line of four, with one scalar."""
    view = _view(
        tmp_path_factory.mktemp("small"),
        {
            IMAGE: ([3, 5], "uint16", np.arange(15, dtype=np.uint16).reshape(3, 5)),
            LINE: ([4], "float64", [1.0, 2.0, 3.0, 4.0]),
        },
    )
    with build(view, [], anchor_s=T0.timestamp()) as built:
        yield built


def _seed(archive, knobs, **options):
    scalars, waveforms = StubCollection(), StubCollection()
    report = seed_base(scalars, archive, knobs, t0=T0, waveforms=waveforms, **options)
    return report, scalars, waveforms


def test_the_seed_leaves_an_oversize_waveform_out_and_says_so(small_archive, caplog):
    knobs = _knobs(waveform_max_elements=6)

    with caplog.at_level(logging.INFO):
        report, scalars, waveforms = _seed(small_archive, knobs)

    assert {key for doc in waveforms.documents for key in doc} == {
        DATE_FIELD,
        EXPIRE_FIELD,
        field_name(LINE),
    }
    assert len(waveforms.documents) == INSTANTS
    assert all(doc[field_name(LINE)] == [1.0, 2.0, 3.0, 4.0] for doc in waveforms.documents)
    # The scalar and the line are seeded; the image is not counted.
    assert report.channels == 2
    assert knobs.waveform_note(IMAGE, [3, 5]) in caplog.text
    assert LINE not in caplog.text
    # The fingerprint is the deploy's: taken over every channel of the view.
    assert scalars.manifest["fingerprint"] == seed_fingerprint(
        knobs, small_archive.addresses, compression="zstd"
    )


def test_the_seed_stores_an_oversize_waveform_as_block_means_and_says_so(small_archive, caplog):
    knobs = _downsample(6)

    with caplog.at_level(logging.INFO):
        report, _, waveforms = _seed(small_archive, knobs)

    images = [doc for doc in waveforms.documents if field_name(IMAGE) in doc]
    lines = [doc for doc in waveforms.documents if field_name(LINE) in doc]
    assert len(images) == len(lines) == INSTANTS
    for doc in images:
        assert doc[field_name(IMAGE)] == [3.0, 5.0, 6.5, 10.5, 12.5, 14.0]
        assert dict(doc[REDUCTION_FIELD]) == {
            "shape": [3, 5],
            "stored_shape": [2, 3],
            "factors": [2, 2],
            "values": "mean",
        }
    assert all(REDUCTION_FIELD not in doc for doc in lines)
    assert report.channels == 3
    assert knobs.waveform_note(IMAGE, [3, 5]) in caplog.text


def test_an_unchanging_waveform_is_reduced_once_for_the_whole_seed(small_archive, monkeypatch):
    calls: list[tuple[int, ...]] = []
    reduce = StoredWaveform.reduce

    def counted(self, values):
        calls.append(self.shape)
        return reduce(self, values)

    monkeypatch.setattr(StoredWaveform, "reduce", counted)

    # One timestamp a chunk, so every trace is in a chunk of its own.
    _, _, waveforms = _seed(small_archive, _downsample(6), chunk_size=1)

    assert sorted(calls) == [(3, 5), (4,)]
    assert len(waveforms.documents) == 2 * INSTANTS


def test_an_unchanging_trace_is_encoded_once_for_all_its_documents(small_archive, monkeypatch):
    """The driver is handed each document already encoded, the trace's bytes
    the same in all of them, so no instant costs an encoding of the trace."""
    import bson
    from bson.raw_bson import RawBSONDocument

    encoded: list[str] = []
    encode = bson.encode

    def counted(document, *args, **kwargs):
        encoded.extend(key for key in document if key in (field_name(IMAGE), field_name(LINE)))
        return encode(document, *args, **kwargs)

    monkeypatch.setattr(bson, "encode", counted)

    _, _, waveforms = _seed(small_archive, _downsample(6), chunk_size=1)

    assert sorted(encoded) == sorted([field_name(IMAGE), field_name(LINE)])
    assert all(isinstance(doc, RawBSONDocument) for doc in waveforms.documents)
    images = [doc for doc in waveforms.documents if field_name(IMAGE) in doc]
    assert len(images) == INSTANTS


def test_an_encoded_document_is_the_document_the_seed_builds(small_archive):
    """Key for key and in the same order, with the reduction where there is one."""
    import bson

    knobs = _downsample(6)
    _, _, waveforms = _seed(small_archive, knobs)

    for channel, shape, held in ((IMAGE, [3, 5], np.arange(15)), (LINE, [4], [1.0, 2.0, 3.0, 4.0])):
        stored = knobs.stored_waveform(channel, shape)
        for doc in [doc for doc in waveforms.documents if field_name(channel) in doc][:3]:
            built = waveform_document(
                channel, doc[DATE_FIELD], held, expire_at=doc[EXPIRE_FIELD], stored=stored
            )
            options = bson.CodecOptions(tz_aware=True)
            assert doc.raw == bson.encode(built, codec_options=options)
            assert list(doc) == list(built)


def test_without_the_driver_s_encoder_the_seed_writes_plain_documents(small_archive, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "bson", None)

    _, _, waveforms = _seed(small_archive, _downsample(6))

    assert all(type(doc) is dict for doc in waveforms.documents)
    assert len(waveforms.documents) == 2 * INSTANTS


def test_a_seed_whose_rule_cannot_be_honoured_writes_nothing(small_archive):
    scalars, waveforms = StubCollection(), StubCollection()

    with pytest.raises(ValueError, match="waveform_oversize"):
        seed_base(
            scalars,
            small_archive,
            _knobs(waveform_oversize="crop"),
            t0=T0,
            waveforms=waveforms,
        )

    assert scalars.documents == [] and waveforms.documents == []
    assert scalars.manifest is None


class _CountingStore(StubCollection):
    """A store that counts what it is sent and keeps none of it."""

    def __init__(self) -> None:
        super().__init__()
        self.inserted = 0
        self.largest_insert = 0

    def insert_many(self, documents, **kwargs):
        self.inserted += len(documents)
        self.largest_insert = max(self.largest_insert, len(documents))


def test_the_seed_of_large_frames_costs_a_few_frames_not_one_copy_an_instant(tmp_path):
    """Two frames over 144 instants: a float64 copy and a list for each trace
    would be some 60 MB an instant, gigabytes over the window."""
    rng = np.random.default_rng(3)
    frames = {
        f"CAM{index}:image": (
            FRAME_SHAPE,
            "uint16",
            rng.integers(0, 4096, size=FRAME_SHAPE, dtype=np.uint16),
        )
        for index in range(2)
    }
    knobs = SeedKnobs(
        retention_days=1,
        hot_span_hours=1,
        hot_cadence_sec=600,
        tail_cadence_sec=600,
        waveform_oversize="downsample",
    )
    scalars, waveforms = StubCollection(), _CountingStore()

    with build(_view(tmp_path, frames), [], anchor_s=T0.timestamp()) as archive:
        tracemalloc.start()
        try:
            seed_base(scalars, archive, knobs, t0=T0, waveforms=waveforms)
            _held, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    assert waveforms.inserted == 2 * INSTANTS
    # A stored frame is 360,705 doubles, 5.6 MB as the store receives it, and
    # the seed holds the inserts in flight: five of six frames each.
    assert peak < 250 * 2**20
    # An insert carries about 2,000,000 stored elements, whatever the window.
    assert waveforms.largest_insert == 6


def test_the_waveform_store_s_name_is_unchanged():
    assert waveform_collection("pv_history") == "pv_history_waveforms"


# ---------------------------------------------------------------------------
# The size of a reduced waveform
# ---------------------------------------------------------------------------


def _reduced(limit: int, target: int, **rule: Any) -> SeedKnobs:
    return _knobs(
        waveform_max_elements=limit,
        waveform_oversize="downsample",
        waveform_reduced_elements=target,
        **rule,
    )


def test_a_reduced_waveform_is_as_large_as_the_limit_allows_unless_the_block_says_otherwise():
    from osprey.cli.build_profile_archiver import VAArchiverConfig

    assert VAArchiverConfig().waveform_reduced_elements is None
    assert SeedKnobs().waveform_reduced_elements is None
    unstated = SeedKnobs(waveform_oversize="downsample")
    stated = SeedKnobs(waveform_oversize="downsample", waveform_reduced_elements=500_000)

    assert unstated.stored_waveform(IMAGE, FRAME_SHAPE).stored_shape == (519, 695)
    assert stated.stored_waveform(IMAGE, FRAME_SHAPE) == unstated.stored_waveform(
        IMAGE, FRAME_SHAPE
    )


@pytest.mark.parametrize(
    ("shape", "stored_shape"),
    [
        # Above the limit: block means of at most 16,000 elements.
        ([1038, 1390], (104, 139)),
        ([1250, 1880], (97, 145)),
        ([1_000_000], (15_874,)),
        # At the limit or below: whole, however far above the reduced size.
        ([500_000], (500_000,)),
        ([342, 1300], (342, 1300)),
        ([131_072], (131_072,)),
        ([26_240], (26_240,)),
        ([1024], (1024,)),
    ],
)
def test_the_limit_says_which_waveform_is_reduced_and_the_reduced_size_to_what(shape, stored_shape):
    knobs = SeedKnobs(waveform_oversize="downsample", waveform_reduced_elements=16_000)

    stored = knobs.stored_waveform(IMAGE, shape)

    assert stored.stored_shape == stored_shape
    assert stored.reduced == (np.prod(shape) > 500_000)
    assert not stored.reduced or np.prod(stored.stored_shape) <= 16_000


def test_the_reduced_size_changes_nothing_of_a_waveform_left_out():
    knobs = _knobs(waveform_max_elements=6, waveform_reduced_elements=2)

    assert knobs.stored_waveform(IMAGE, [3, 5]) is None
    assert knobs.stored_waveform(LINE, [4]) == StoredWaveform((4,), (1,))
    assert knobs.waveform_note(IMAGE, [3, 5]) == _knobs(waveform_max_elements=6).waveform_note(
        IMAGE, [3, 5]
    )


def test_the_reduced_size_is_read_from_a_rendered_config_where_it_is_stated():
    stated = SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_reduced_elements": 16_000}})
    unstated = SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_reduced_elements": None}})

    assert stated.waveform_reduced_elements == 16_000
    assert unstated == SeedKnobs.from_config({"va_archiver": SMALL}) == _knobs()
    with pytest.raises(ValueError, match="waveform_reduced_elements must be an integer"):
        SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_reduced_elements": "small"}})


@pytest.mark.parametrize("target", [0, -4, 25, 1_000_000])
def test_a_reduced_size_below_one_or_above_the_limit_is_refused(target):
    with pytest.raises(
        ValueError,
        match=r"waveform_reduced_elements.*between 1 and waveform_max_elements \(24\)",
    ):
        _knobs(waveform_max_elements=24, waveform_reduced_elements=target).validate()
    _knobs(waveform_max_elements=24, waveform_reduced_elements=24).validate()
    _knobs(waveform_max_elements=24, waveform_reduced_elements=1).validate()


def test_the_note_names_the_reduced_size_where_the_block_states_it():
    assert _reduced(6, 2).waveform_note(IMAGE, [3, 5]) == (
        f"waveform {IMAGE} (15 elements, shape [3, 5]) is above "
        "va_archiver.waveform_max_elements (6) and is archived as block means: "
        "factors [3, 3], stored shape [1, 2], 2 elements "
        "(va_archiver.waveform_oversize: downsample, va_archiver.waveform_reduced_elements: 2)"
    )
    assert _reduced(6, 2).waveform_note(LINE, [4]) is None


def test_the_seed_reduces_to_the_reduced_size_and_stores_the_rest_whole(small_archive):
    _, _, waveforms = _seed(small_archive, _reduced(6, 2))

    images = [doc for doc in waveforms.documents if field_name(IMAGE) in doc]
    lines = [doc for doc in waveforms.documents if field_name(LINE) in doc]
    assert len(images) == len(lines) == INSTANTS
    # Blocks of three columns and all three rows, the last block two columns.
    assert images[0][field_name(IMAGE)] == [6.0, 8.5]
    assert images[0][REDUCTION_FIELD]["stored_shape"] == [1, 2]
    assert lines[0][field_name(LINE)] == [1.0, 2.0, 3.0, 4.0]
    assert REDUCTION_FIELD not in lines[0]


def test_the_fingerprint_counts_the_reduced_size_only_away_from_the_limit():
    default = seed_fingerprint(_downsample(6), [IMAGE], compression="zstd")
    same = seed_fingerprint(_reduced(6, 6), [IMAGE], compression="zstd")
    smaller = seed_fingerprint(_reduced(6, 2), [IMAGE], compression="zstd")

    assert default == same
    assert default["waveform_reduced_elements"] is None
    assert smaller["waveform_reduced_elements"] == 2

    collection = StubCollection()
    older = {key: value for key, value in default.items() if "reduced" not in key}
    _write_manifest(collection, older, generated_until=T0)
    assert compare_fingerprint(collection, default).state is SeedState.MATCH
    assert compare_fingerprint(collection, smaller).state is SeedState.MISMATCH


# ---------------------------------------------------------------------------
# The cadence of a reduced waveform
# ---------------------------------------------------------------------------


def _hourly(**rule: Any) -> SeedKnobs:
    return _knobs(waveform_reduced_cadence_sec=3600, **rule)


def test_a_waveform_is_archived_at_the_tail_cadence_unless_the_block_says_otherwise():
    from osprey.cli.build_profile_archiver import VAArchiverConfig

    assert VAArchiverConfig().waveform_reduced_cadence_sec is None
    assert SeedKnobs().waveform_reduced_cadence_sec is None
    assert SeedKnobs().waveform_grid_s == SeedKnobs().tail_cadence_sec == 60
    assert SeedKnobs(tail_cadence_sec=120, hot_cadence_sec=10).waveform_grid_s == 120
    assert _hourly().waveform_grid_s == 3600


def test_the_cadence_is_read_from_a_rendered_config_where_it_is_stated():
    stated = SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_reduced_cadence_sec": 1800}})
    unstated = SeedKnobs.from_config(
        {"va_archiver": {**SMALL, "waveform_reduced_cadence_sec": None}}
    )

    assert stated.waveform_grid_s == 1800
    assert unstated == SeedKnobs.from_config({"va_archiver": SMALL}) == _knobs()


@pytest.mark.parametrize("cadence", [0, -600, 900, 300])
def test_a_cadence_off_the_tail_grid_is_refused(cadence):
    with pytest.raises(
        ValueError, match=r"waveform_reduced_cadence_sec.*whole multiple of tail_cadence"
    ):
        _knobs(waveform_reduced_cadence_sec=cadence).validate()


def test_the_key_that_slowed_every_waveform_is_refused_by_its_new_name():
    """A config that states the earlier key is not read as if it stated nothing."""
    with pytest.raises(ValueError) as refusal:
        SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_cadence_sec": 3600}})

    message = str(refusal.value)
    assert "va_archiver.waveform_cadence_sec is now va_archiver.waveform_reduced_cadence_sec" in (
        message
    )
    assert "stored whole" in message
    assert SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_cadence_sec": None}}) == (
        _knobs()
    )


def test_the_seed_slows_the_reduced_waveform_and_no_other(small_archive):
    """The reduced image is stored on the hour; the line, stored whole, at the
    tail cadence as without the key. Each trace sits on an instant that also
    holds a scalar snapshot and is kept for the retention span."""
    knobs = _hourly(waveform_max_elements=6, waveform_oversize="downsample")

    _, scalars, waveforms = _seed(small_archive, knobs)

    snapshots = {doc[DATE_FIELD] for doc in scalars.documents}
    assert len(snapshots) == INSTANTS
    stored_every = {IMAGE: 3600, LINE: 600}
    for channel, cadence in stored_every.items():
        traces = [doc for doc in waveforms.documents if field_name(channel) in doc]
        assert len(traces) == 86_400 // cadence
        for doc in traces:
            # An encoded document answers its dates without a zone; they are UTC.
            date = doc[DATE_FIELD].replace(tzinfo=UTC)
            assert date.timestamp() % cadence == 0
            assert date in snapshots
            assert (doc[EXPIRE_FIELD] - doc[DATE_FIELD]).total_seconds() == knobs.retention_s


def test_the_cadence_changes_nothing_where_no_waveform_is_reduced(small_archive):
    """Every waveform is at the limit or below, or the larger one is left out:
    what is stored is stored whole, at the tail cadence."""
    for rule in ({}, {"waveform_max_elements": 6}):
        _, _, default = _seed(small_archive, _knobs(**rule))
        _, _, hourly = _seed(small_archive, _hourly(**rule))

        assert [doc.raw for doc in hourly.documents] == [doc.raw for doc in default.documents]
        assert len(default.documents) % INSTANTS == 0


def test_a_cadence_equal_to_the_tail_changes_nothing(small_archive):
    rule = {"waveform_max_elements": 6, "waveform_oversize": "downsample"}
    _, _, default = _seed(small_archive, _knobs(**rule))
    _, _, stated = _seed(small_archive, _knobs(waveform_reduced_cadence_sec=600, **rule))

    assert [doc.raw for doc in stated.documents] == [doc.raw for doc in default.documents]


def test_the_fingerprint_counts_the_cadence_only_away_from_the_tail():
    default = seed_fingerprint(_knobs(), [IMAGE], compression="zstd")
    same = seed_fingerprint(_knobs(waveform_reduced_cadence_sec=600), [IMAGE], compression="zstd")
    hourly = seed_fingerprint(_hourly(), [IMAGE], compression="zstd")

    assert default == same
    assert default["waveform_reduced_cadence_sec"] is None
    assert hourly["waveform_reduced_cadence_sec"] == 3600

    collection = StubCollection()
    older = {key: value for key, value in default.items() if not key.startswith("waveform")}
    _write_manifest(collection, older, generated_until=T0)
    assert compare_fingerprint(collection, default).state is SeedState.MATCH
    assert compare_fingerprint(collection, hourly).state is SeedState.MISMATCH


def test_a_store_seeded_while_the_cadence_slowed_every_waveform_is_seeded_again():
    """Its manifest states the cadence under the earlier key, and its whole
    waveforms are on that grid: the same number under the key of today does
    not describe it."""
    collection = StubCollection()
    hourly = seed_fingerprint(_hourly(), [IMAGE], compression="zstd")
    earlier = {key: value for key, value in hourly.items() if "reduced" not in key}
    _write_manifest(collection, earlier | {"waveform_cadence_sec": 3600}, generated_until=T0)

    comparison = compare_fingerprint(collection, hourly)

    assert comparison.state is SeedState.MISMATCH
    assert comparison.differences == (("waveform_reduced_cadence_sec", None, 3600),)


# ---------------------------------------------------------------------------
# Images stored by their dimensions
# ---------------------------------------------------------------------------


def _images(**rule: Any) -> SeedKnobs:
    return _knobs(waveform_reduce_images=True, **rule)


def test_an_image_is_stored_by_its_size_unless_the_block_says_otherwise():
    from osprey.cli.build_profile_archiver import VAArchiverConfig

    assert VAArchiverConfig().waveform_reduce_images is False
    assert SeedKnobs().waveform_reduce_images is False
    # Both other keys stated, the image below the limit: whole, at the tail cadence.
    knobs = _hourly(waveform_reduced_elements=2)
    stored = knobs.stored_waveform(IMAGE, [3, 5])
    assert not stored.reduced
    assert not knobs.waveform_on_reduced_grid(stored)


@pytest.mark.parametrize(
    ("shape", "stored_shape"),
    [
        # An image, whatever the limit and the mode say: at most 16,000 elements.
        ([1038, 1390], (104, 139)),
        ([1036, 1391], (104, 140)),
        ([1250, 1880], (97, 145)),
        ([342, 1300], (57, 217)),
        ([300, 300], (100, 100)),
        ([3, 300, 300], (1, 100, 100)),
        # An image of no more elements than that: whole.
        ([100, 160], (100, 160)),
        ([3, 5], (3, 5)),
        # One axis longer than one is no image: the rule of its size.
        ([131_072], (131_072,)),
        ([1, 131_072], (1, 131_072)),
        ([26_240, 1], (26_240, 1)),
        ([500_000], (500_000,)),
    ],
)
def test_an_image_is_reduced_whatever_its_size_and_a_trace_is_not(shape, stored_shape):
    knobs = SeedKnobs(waveform_reduce_images=True, waveform_reduced_elements=16_000)

    stored = knobs.stored_waveform(IMAGE, shape)

    assert stored.stored_shape == stored_shape
    assert len(stored.stored_shape) == len(shape)
    image = sum(n > 1 for n in shape) >= 2
    assert not image or np.prod(stored.stored_shape) <= 16_000
    assert stored.reduced == (image and np.prod(shape) > 16_000)
    assert knobs.waveform_on_reduced_grid(stored) == image


def test_a_trace_above_the_limit_keeps_the_mode_and_an_image_is_never_left_out():
    omit = SeedKnobs(waveform_reduce_images=True, waveform_reduced_elements=16_000)
    downsample = SeedKnobs(
        waveform_reduce_images=True,
        waveform_reduced_elements=16_000,
        waveform_oversize="downsample",
    )

    assert omit.stored_waveform(LINE, [1_000_000]) is None
    assert downsample.stored_waveform(LINE, [1_000_000]).stored_shape == (15_874,)
    assert omit.stored_waveform(IMAGE, [1250, 1880]) == downsample.stored_waveform(
        IMAGE, [1250, 1880]
    )
    assert downsample.waveform_on_reduced_grid(downsample.stored_waveform(LINE, [1_000_000]))


def test_the_image_rule_is_read_from_a_rendered_config_and_needs_the_reduced_size():
    block = {**SMALL, "waveform_reduced_elements": 2, "waveform_reduce_images": True}

    assert SeedKnobs.from_config({"va_archiver": block}) == _images(waveform_reduced_elements=2)
    assert SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_reduce_images": False}}) == (
        _knobs()
    )
    with pytest.raises(ValueError, match=r"waveform_reduce_images needs va_archiver.waveform_r"):
        SeedKnobs.from_config({"va_archiver": {**SMALL, "waveform_reduce_images": True}})
    with pytest.raises(ValueError, match=r"waveform_reduce_images must be true or false"):
        SeedKnobs.from_config({"va_archiver": {**block, "waveform_reduce_images": "yes"}})


def test_the_note_says_an_image_is_reduced_for_being_one():
    note = SeedKnobs(waveform_reduce_images=True, waveform_reduced_elements=16_000).waveform_note(
        IMAGE, [300, 300]
    )

    assert note == (
        f"waveform {IMAGE} (90,000 elements, shape [300, 300]) is an image and is archived "
        "as block means: factors [3, 3], stored shape [100, 100], 10,000 elements "
        "(va_archiver.waveform_reduce_images: true, va_archiver.waveform_reduced_elements: 16,000)"
    )


def test_the_seed_reduces_and_slows_the_image_below_the_limit_and_no_trace(small_archive):
    """Nothing is above the default limit. The image is block means of at most
    two elements on the hour, each axis cut; the line is whole at the tail
    cadence, as without the key."""
    knobs = _images(waveform_reduced_elements=2, waveform_reduced_cadence_sec=3600)

    _, _, waveforms = _seed(small_archive, knobs)
    _, _, default = _seed(small_archive, _knobs())

    images = [doc for doc in waveforms.documents if field_name(IMAGE) in doc]
    lines = [doc for doc in waveforms.documents if field_name(LINE) in doc]
    assert len(images) == 24
    assert all(doc[DATE_FIELD].replace(tzinfo=UTC).timestamp() % 3600 == 0 for doc in images)
    assert images[0][REDUCTION_FIELD]["stored_shape"] == [1, 2]
    assert images[0][field_name(IMAGE)] == [6.0, 8.5]
    assert [doc.raw for doc in lines] == [
        doc.raw for doc in default.documents if field_name(LINE) in doc
    ]


def test_an_image_small_enough_to_be_whole_is_still_on_the_grid_of_the_images(small_archive):
    knobs = _images(waveform_reduced_elements=15, waveform_reduced_cadence_sec=3600)

    _, _, waveforms = _seed(small_archive, knobs)

    images = [doc for doc in waveforms.documents if field_name(IMAGE) in doc]
    assert len(images) == 24
    assert REDUCTION_FIELD not in images[0]
    assert images[0][field_name(IMAGE)] == [float(n) for n in range(15)]
    assert len(waveforms.documents) == 24 + INSTANTS


def test_the_fingerprint_counts_the_image_rule_only_where_it_is_on():
    off = seed_fingerprint(_knobs(waveform_reduced_elements=2), [IMAGE], compression="zstd")
    on = seed_fingerprint(_images(waveform_reduced_elements=2), [IMAGE], compression="zstd")

    assert off["waveform_reduce_images"] is None
    assert on["waveform_reduce_images"] is True

    collection = StubCollection()
    older = {key: value for key, value in off.items() if key != "waveform_reduce_images"}
    _write_manifest(collection, older, generated_until=T0)
    assert compare_fingerprint(collection, off).state is SeedState.MATCH
    assert compare_fingerprint(collection, on).state is SeedState.MISMATCH


# ---------------------------------------------------------------------------
# What the archived waveforms cost
# ---------------------------------------------------------------------------


def test_the_cost_note_states_each_cadence_the_documents_and_the_size():
    knobs = SeedKnobs(
        waveform_oversize="downsample",
        waveform_reduced_elements=16_000,
        waveform_reduced_cadence_sec=3600,
    )

    lines = knobs.waveform_cost_notes({IMAGE: FRAME_SHAPE, LINE: [1024], "dev/trace": [131_072]})

    assert lines == [
        "1 waveform is archived every 3,600 s (va_archiver.waveform_reduced_cadence_sec) "
        "over 30 days, 1 above va_archiver.waveform_max_elements: 720 documents a channel, "
        "about 148.2 MB",
        f"waveform {IMAGE}: 720 documents of [104, 139] block means, about 148.2 MB",
        "2 other waveforms are archived whole every 60 s (va_archiver.tail_cadence_sec): "
        "43,200 documents a channel, about 86.4 GB",
        "3 archived waveforms: about 86.5 GB before the store compresses it",
    ]


def test_the_cost_note_counts_the_images_and_the_waveforms_above_the_limit():
    knobs = SeedKnobs(
        waveform_oversize="downsample",
        waveform_reduce_images=True,
        waveform_reduced_elements=16_000,
        waveform_reduced_cadence_sec=3600,
    )
    shapes = {
        IMAGE: FRAME_SHAPE,
        "CAM:small": [300, 300],
        "CAM:thumb": [100, 100],
        "dev/long": [1_000_000],
        LINE: [1024],
    }

    lines = knobs.waveform_cost_notes(shapes)

    assert lines == [
        "4 waveforms are archived every 3,600 s (va_archiver.waveform_reduced_cadence_sec) "
        "over 30 days, 3 as images (va_archiver.waveform_reduce_images) and 1 above "
        "va_archiver.waveform_max_elements: 720 documents a channel, about 511.9 MB",
        f"waveform {IMAGE}: 720 documents of [104, 139] block means, about 148.2 MB",
        "waveform CAM:small: 720 documents of [100, 100] block means, about 100.1 MB",
        "waveform dev/long: 720 documents of [15874] block means, about 163.5 MB",
        "1 other waveform is archived whole every 60 s (va_archiver.tail_cadence_sec): "
        "43,200 documents a channel, about 575.7 MB",
        "5 archived waveforms: about 1.1 GB before the store compresses it",
    ]


def test_the_cost_note_of_images_at_the_tail_cadence_still_counts_them():
    knobs = SeedKnobs(waveform_reduce_images=True, waveform_reduced_elements=16_000)

    lines = knobs.waveform_cost_notes({IMAGE: [300, 300]})

    assert lines[0] == (
        "1 waveform is archived every 60 s (va_archiver.tail_cadence_sec) over 30 days, "
        "1 as image (va_archiver.waveform_reduce_images): 43,200 documents a channel, "
        "about 6.0 GB"
    )


def test_the_cost_note_of_one_cadence_is_one_line_for_every_waveform():
    """Unstated, or stated as the tail cadence, or with no waveform reduced."""
    shapes = {IMAGE: FRAME_SHAPE, LINE: [4]}
    first = (
        "a waveform is archived every 60 s (va_archiver.tail_cadence_sec) over "
        "30 days: 43,200 documents a channel"
    )
    reduced = SeedKnobs(waveform_oversize="downsample", waveform_reduced_elements=16_000)
    same = SeedKnobs(
        waveform_oversize="downsample",
        waveform_reduced_elements=16_000,
        waveform_reduced_cadence_sec=60,
    )
    whole = SeedKnobs(waveform_max_elements=1_000_000 - 1, waveform_reduced_cadence_sec=3600)
    whole_lines = whole.waveform_cost_notes({LINE: [4]})

    assert reduced.waveform_cost_notes(shapes) == same.waveform_cost_notes(shapes)
    assert reduced.waveform_cost_notes(shapes)[0] == first
    assert whole_lines == [
        first,
        "1 archived waveform: about 6.2 MB before the store compresses it",
    ]


def test_the_cost_note_is_the_size_of_the_documents_the_store_receives():
    import bson

    for elements in (1, 10, 11, 14_456, 360_705):
        document = waveform_document(IMAGE, T0, np.zeros(elements), expire_at=T0)
        assert 0 <= archive_module._trace_bytes(elements) - len(bson.encode(document)) < 100


def test_the_cost_note_warns_of_a_store_above_a_hundred_gigabytes():
    knobs = SeedKnobs(waveform_oversize="downsample")

    lines = knobs.waveform_cost_notes({IMAGE: FRAME_SHAPE})

    assert lines[0].startswith("a waveform is archived every 60 s (va_archiver.tail_cadence_sec)")
    assert "43,200 documents of [519, 695] block means, about 244.5 GB" in lines[1]
    assert lines[-1].startswith("warning: the waveform archive is above 100.0 GB; raise ")
    assert "va_archiver.waveform_reduced_cadence_sec" in lines[-1]
    assert "va_archiver.waveform_reduced_elements" in lines[-1]
    hourly = SeedKnobs(waveform_oversize="downsample", waveform_reduced_cadence_sec=3600)
    assert not any("warning" in line for line in hourly.waveform_cost_notes({IMAGE: FRAME_SHAPE}))


def test_the_cost_note_says_nothing_of_an_archive_without_waveforms():
    assert SeedKnobs().waveform_cost_notes({}) == []
    assert SeedKnobs().waveform_cost_notes({IMAGE: FRAME_SHAPE}) == []


def test_the_seed_logs_the_cost(small_archive, caplog):
    knobs = _hourly(waveform_max_elements=6, waveform_oversize="downsample")

    with caplog.at_level(logging.INFO):
        _seed(small_archive, knobs)

    lines = knobs.waveform_cost_notes({IMAGE: [3, 5], LINE: [4]})
    assert len(lines) == 4
    for line in lines:
        assert line in caplog.text
