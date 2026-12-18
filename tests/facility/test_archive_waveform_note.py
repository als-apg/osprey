"""The build names every waveform the stored archive leaves out or reduces.

A render with a ``va_archiver`` block archives its simulator view's channels.
The block's size rule leaves a waveform above ``waveform_max_elements`` out of
the archive, or stores it as block means. The build states the outcome per
channel when it writes the view, with the channel's size, the limit and the
factors, and says nothing of a waveform the archive holds whole or of a render
that archives nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from osprey.facility.views.outputs import render_facility_outputs
from tests.facility.served_tree import IN_PROCESS_RENDER_CONFIG, served_facility

IMAGE = "CAM:image"
LINE = "dev/screen/profile"
CHANNELS: dict[str, dict[str, Any]] = {
    IMAGE: {"value_type": "waveform", "element_type": "uint16", "shape": [4, 6]},
    LINE: {"value_type": "waveform", "shape": [4]},
}


def _render(root: Path, va_archiver: dict[str, Any] | None) -> None:
    served = served_facility(root, readings=[IMAGE, LINE], channels=CHANNELS)
    config = dict(IN_PROCESS_RENDER_CONFIG)
    if va_archiver is not None:
        config["va_archiver"] = va_archiver
    render_dir = root / "build"
    render_dir.mkdir()
    render_facility_outputs(
        render_dir, served.document, config, served.facility, omitted_reported=set()
    )


def test_a_waveform_left_out_is_named_with_its_size_and_the_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _render(tmp_path, {"waveform_max_elements": 23})

    printed = " ".join(capsys.readouterr().err.split())

    assert (
        f"waveform {IMAGE} (24 elements, shape [4, 6]) is above "
        "va_archiver.waveform_max_elements (23) and is left out of the archive "
        "(va_archiver.waveform_oversize: omit)"
    ) in printed
    assert LINE not in printed


def test_a_reduced_waveform_is_named_with_its_factors_and_stored_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _render(tmp_path, {"waveform_max_elements": 23, "waveform_oversize": "downsample"})

    printed = " ".join(capsys.readouterr().err.split())

    assert (
        f"waveform {IMAGE} (24 elements, shape [4, 6]) is above "
        "va_archiver.waveform_max_elements (23) and is archived as block means: "
        "factors [2, 2], stored shape [2, 3], 6 elements "
        "(va_archiver.waveform_oversize: downsample)"
    ) in printed
    assert LINE not in printed


@pytest.mark.parametrize("va_archiver", [None, {}, {"waveform_max_elements": 24}])
def test_nothing_is_said_where_nothing_is_left_out_or_reduced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], va_archiver: dict[str, Any] | None
) -> None:
    _render(tmp_path, va_archiver)

    assert "waveform" not in capsys.readouterr().err


def test_the_view_is_handed_the_rule_and_the_grid_and_nothing_else_of_the_block() -> None:
    """A view is written again when a key it reads moves, so it reads the keys
    the two notes are computed from: the rule, and the grid the cost follows."""
    from osprey.facility.views import VIEWS

    (simulator,) = [view for view in VIEWS if view.name == "simulator"]

    assert sorted(key for key in simulator.reads if key.startswith("va_archiver")) == [
        "va_archiver.hot_cadence_sec",
        "va_archiver.hot_span_hours",
        "va_archiver.retention_days",
        "va_archiver.tail_cadence_sec",
        "va_archiver.waveform_max_elements",
        "va_archiver.waveform_oversize",
        "va_archiver.waveform_reduce_images",
        "va_archiver.waveform_reduced_cadence_sec",
        "va_archiver.waveform_reduced_elements",
    ]


def test_the_build_states_what_a_reduced_waveform_costs_at_the_cadence_in_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _render(
        tmp_path,
        {
            "waveform_max_elements": 23,
            "waveform_oversize": "downsample",
            "retention_days": 2,
            "waveform_reduced_cadence_sec": 3600,
        },
    )

    printed = " ".join(capsys.readouterr().err.split())

    assert (
        "1 waveform is archived every 3,600 s (va_archiver.waveform_reduced_cadence_sec) "
        "over 2 days, 1 above va_archiver.waveform_max_elements: 48 documents a channel, "
        "about 8.0 kB"
    ) in printed
    assert f"waveform {IMAGE}: 48 documents of [2, 3] block means, about 8.0 kB" in printed
    # The line of four is at the limit or below: whole, at the tail cadence.
    assert (
        "1 other waveform is archived whole every 60 s (va_archiver.tail_cadence_sec): "
        "2,880 documents a channel, about 414.7 kB"
    ) in printed
    assert "2 archived waveforms: about 422.7 kB before the store compresses it" in printed
    assert "warning" not in printed


def test_the_build_counts_the_images_stored_by_their_dimensions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The image is below the limit and no mode asks for block means: the
    key alone reduces it and puts it on the reduced grid."""
    _render(
        tmp_path,
        {
            "retention_days": 2,
            "waveform_reduce_images": True,
            "waveform_reduced_elements": 6,
            "waveform_reduced_cadence_sec": 3600,
        },
    )

    printed = " ".join(capsys.readouterr().err.split())

    assert (
        f"waveform {IMAGE} (24 elements, shape [4, 6]) is an image and is archived as block "
        "means: factors [2, 2], stored shape [2, 3], 6 elements "
        "(va_archiver.waveform_reduce_images: true, va_archiver.waveform_reduced_elements: 6)"
    ) in printed
    assert (
        "1 waveform is archived every 3,600 s (va_archiver.waveform_reduced_cadence_sec) "
        "over 2 days, 1 as image (va_archiver.waveform_reduce_images): 48 documents a "
        "channel, about 8.0 kB"
    ) in printed
    assert (
        "1 other waveform is archived whole every 60 s (va_archiver.tail_cadence_sec): "
        "2,880 documents a channel, about 414.7 kB"
    ) in printed
    assert "2 archived waveforms: about 422.7 kB before the store compresses it" in printed


def test_the_build_states_the_reduced_size_the_block_asks_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _render(
        tmp_path,
        {
            "waveform_max_elements": 23,
            "waveform_oversize": "downsample",
            "waveform_reduced_elements": 2,
        },
    )

    printed = " ".join(capsys.readouterr().err.split())

    assert (
        f"waveform {IMAGE} (24 elements, shape [4, 6]) is above "
        "va_archiver.waveform_max_elements (23) and is archived as block means: "
        "factors [4, 4], stored shape [1, 2], 2 elements "
        "(va_archiver.waveform_oversize: downsample, va_archiver.waveform_reduced_elements: 2)"
    ) in printed
    assert f"waveform {IMAGE}: 43,200 documents of [1, 2] block means" in printed
    assert LINE not in printed


def test_the_build_warns_of_a_waveform_archive_above_a_hundred_gigabytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Sixty years of a trace a minute: the size comes from the grid alone."""
    _render(
        tmp_path,
        {"waveform_max_elements": 23, "waveform_oversize": "downsample", "retention_days": 400_000},
    )

    printed = " ".join(capsys.readouterr().err.split())

    assert "(va_archiver.tail_cadence_sec) over 400000 days" in printed
    assert "warning: the waveform archive is above 100.0 GB; raise" in printed
