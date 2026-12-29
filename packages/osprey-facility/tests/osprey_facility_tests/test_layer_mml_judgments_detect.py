"""Tests for pending-judgment detection.

``pending_judgments`` reads one raw family view and asks the reviewer about
exactly three shapes: a row beyond the family's devices, a device no channel
list reaches, and a PV several devices share. Everything else stays a rule, so
the negatives are pinned as carefully as the positives: blank slots inside a
full-length list, broadcast rows, zero-length lists, zero-channel families and
a PV repeated across different fields ask nothing.
"""

from __future__ import annotations

import copy
import dataclasses

import pytest

from osprey_facility.layers.mml.family import FamilyView
from osprey_facility.layers.mml.judgments import (
    PendingJudgments,
    PendingRow,
    SupplyGroup,
    pending_judgments,
)


def _view(body: dict, system: str = "SR", name: str = "DCCT") -> FamilyView:
    return FamilyView(system, name, body)


def _pending(body: dict, system: str = "SR", name: str = "DCCT") -> PendingJudgments:
    return pending_judgments(_view(body, system, name))


def _rows(n_devices: int) -> list[list[int]]:
    return [[1, index + 1] for index in range(n_devices)]


class TestIdentity:
    """The view's own grain is carried, never re-derived."""

    def test_system_family_and_device_count_are_carried(self):
        """system, family and n_devices come from the view."""
        pending = _pending({"DeviceList": _rows(2)}, system="LTB", name="bpm-x")
        assert (pending.system, pending.family, pending.n_devices) == ("LTB", "bpm-x", 2)

    def test_body_is_not_modified(self):
        """Detection only reads the body."""
        body = {
            "DeviceList": _rows(2),
            "Monitor": {"ChannelNames": ["P", "P", "Q"]},
        }
        before = copy.deepcopy(body)
        _pending(body)
        assert body == before

    def test_records_are_frozen(self):
        """The records are frozen dataclasses."""
        pending = _pending({"DeviceList": _rows(1), "Monitor": {"ChannelNames": ["A", "B"]}})
        with pytest.raises(dataclasses.FrozenInstanceError):
            pending.rows_beyond[0].index = 0


@pytest.mark.parametrize(
    "body",
    [
        # A list exactly as long as the family asks nothing.
        pytest.param(
            {"DeviceList": _rows(3), "Monitor": {"ChannelNames": ["A", None, "C"]}},
            id="blank_slots_inside_a_full_length_list_are_not_rows",
        ),
        # A broadcast field alongside a 2-row list on 3 devices asks nothing.
        pytest.param(
            {
                "DeviceList": _rows(3),
                "Monitor": {"ChannelNames": ["A", "B"]},
                "Setpoint": {"ChannelNames": ["S"]},
            },
            id="a_broadcast_field_reaches_every_device",
        ),
        # One 2-row and one 1-row list on 3 devices asks nothing.
        pytest.param(
            {
                "DeviceList": _rows(3),
                "Monitor": {"ChannelNames": ["A", "B"], "TangoNames": ["T"]},
            },
            id="a_broadcast_key_of_one_field_reaches_every_device",
        ),
        # A family whose lists are empty or blank has no unbound device.
        pytest.param(
            {
                "DeviceList": _rows(3),
                "Monitor": {"ChannelNames": []},
                "Setpoint": {"ChannelNames": [None, None]},
            },
            id="a_zero_channel_family_asks_nothing",
        ),
        # Devices with no field at all are not unbound devices.
        pytest.param({"DeviceList": _rows(3)}, id="a_family_without_fields_asks_nothing"),
        # One PV in two fields, once each, binds one device twice, not two devices.
        pytest.param(
            {
                "DeviceList": _rows(2),
                "Monitor": {"ChannelNames": ["P", "Q"]},
                "Setpoint": {"ChannelNames": ["P", "R"]},
            },
            id="a_pv_repeated_across_fields_is_not_a_group",
        ),
        # A 1-row list reaching every device is a rule, not a judgment.
        pytest.param(
            {"DeviceList": _rows(3), "Monitor": {"ChannelNames": ["P"]}},
            id="a_broadcast_list_is_not_a_group",
        ),
        # Lists of different lengths ask nothing without a stated device count.
        pytest.param(
            {
                "Monitor": {"ChannelNames": ["A", "B", "C"]},
                "Setpoint": {"ChannelNames": ["D", "E"]},
            },
            id="a_shorter_list_pends_nothing",
        ),
    ],
)
def test_a_family_a_rule_answers_pends_nothing(body):
    assert _pending(body).is_empty


class TestRowsBeyondDevices:
    """Non-blank slots at or past ``n_devices`` of an over-long list."""

    def test_three_rows_on_one_device(self):
        """A DCCT-shaped family of 3 rows on 1 device pends its 2 extra rows."""
        pending = _pending(
            {
                "DeviceList": [[1, 1]],
                "Monitor": {"ChannelNames": ["CURRENT", "LIFETIME", "TOTAL"]},
            }
        )
        assert pending.rows_beyond == (
            PendingRow("Monitor", ("ChannelNames",), 1, "LIFETIME"),
            PendingRow("Monitor", ("ChannelNames",), 2, "TOTAL"),
        )
        assert pending.unbound_devices == ()
        assert pending.groups == ()

    def test_identical_strings_are_one_row(self):
        """``[a, b, b]`` on one device pends one row and no supply group."""
        pending = _pending(
            {
                "DeviceList": [[1, 1]],
                "Monitor": {"ChannelNames": ["A", "B", "B"]},
            }
        )
        assert pending.rows_beyond == (PendingRow("Monitor", ("ChannelNames",), 1, "B"),)
        assert pending.groups == ()

    @pytest.mark.parametrize(
        ("fields", "rows_beyond"),
        [
            # A blank slot past the devices asks nothing.
            pytest.param(
                {"Monitor": {"ChannelNames": ["A", None, "  ", "B"]}},
                (PendingRow("Monitor", ("ChannelNames",), 3, "B"),),
                id="blank_slots_beyond_devices_are_not_rows",
            ),
            # A dual-key row carrying one string is one question on both keys.
            pytest.param(
                {"Monitor": {"ChannelNames": ["A", "B"], "TangoNames": ["A", "B"]}},
                (PendingRow("Monitor", ("ChannelNames", "TangoNames"), 1, "B"),),
                id="one_string_on_both_keys_is_one_row",
            ),
            # A dual-key row whose keys differ is one question per string.
            pytest.param(
                {"Monitor": {"ChannelNames": ["A", "B"], "TangoNames": ["A", "T"]}},
                (
                    PendingRow("Monitor", ("ChannelNames",), 1, "B"),
                    PendingRow("Monitor", ("TangoNames",), 1, "T"),
                ),
                id="two_strings_on_one_row_are_two_rows",
            ),
            # Fields are asked separately; the signal keys the question inside one.
            pytest.param(
                {"Monitor": {"ChannelNames": ["A", "B"]}, "Setpoint": {"ChannelNames": ["A", "B"]}},
                (
                    PendingRow("Monitor", ("ChannelNames",), 1, "B"),
                    PendingRow("Setpoint", ("ChannelNames",), 1, "B"),
                ),
                id="the_same_string_in_two_fields_is_one_row_per_field",
            ),
        ],
    )
    def test_one_device_pends_one_row_per_field_and_string(self, fields, rows_beyond):
        assert _pending({"DeviceList": [[1, 1]], **fields}).rows_beyond == rows_beyond

    @pytest.mark.parametrize(
        ("names", "signal"),
        [
            # A list longer than the family reaches every device.
            pytest.param(
                ["A", "B", "C"], "C", id="rows_beyond_devices_do_not_leave_devices_unbound"
            ),
            # Only indices below ``n_devices`` are counted.
            pytest.param(["A", "P", "P"], "P", id="a_repetition_beyond_the_devices_is_not_a_group"),
        ],
    )
    def test_a_row_beyond_two_devices_is_the_only_question(self, names, signal):
        pending = _pending({"DeviceList": _rows(2), "Monitor": {"ChannelNames": names}})
        assert pending.unbound_devices == ()
        assert pending.groups == ()
        assert pending.rows_beyond == (PendingRow("Monitor", ("ChannelNames",), 2, signal),)


class TestUnboundDevices:
    """Ordinals past the longest expanded list."""

    def test_three_devices_two_rows(self):
        """A TUNE-shaped family of 3 devices and 2 rows pends device 3."""
        pending = _pending(
            {
                "DeviceList": _rows(3),
                "Monitor": {"ChannelNames": ["A", "B"]},
            }
        )
        assert pending.unbound_devices == (3,)
        assert pending.rows_beyond == ()
        assert pending.groups == ()

    def test_every_unreached_ordinal_is_pending(self):
        """Two devices past the lists are two questions."""
        pending = _pending(
            {
                "DeviceList": _rows(4),
                "Monitor": {"ChannelNames": ["A", "B"]},
            }
        )
        assert pending.unbound_devices == (3, 4)


class TestSharedPVs:
    """One string bound at two or more device indices of one list."""

    def test_two_fields_sharing_an_index_set_are_one_group(self):
        """``[p, p, q]`` and ``[r, r, s]`` on 3 devices pend one group of two PVs."""
        pending = _pending(
            {
                "DeviceList": _rows(3),
                "Monitor": {"ChannelNames": ["P", "P", "Q"]},
                "Setpoint": {"ChannelNames": ["R", "R", "S"]},
            }
        )
        assert pending.groups == (
            SupplyGroup(
                lowest=1,
                ordinals=(1, 2),
                pvs=("P", "R"),
                device_rows=((1, 1), (1, 2)),
                group_only_members=2,
            ),
        )
        assert pending.count == 1

    def test_different_index_sets_are_different_groups(self):
        """Groups are keyed by index set, in lowest-ordinal order."""
        pending = _pending(
            {
                "DeviceList": _rows(3),
                "Monitor": {"ChannelNames": ["P", "P", "Q"]},
                "Setpoint": {"ChannelNames": ["R", "S", "S"]},
            }
        )
        assert [group.ordinals for group in pending.groups] == [(1, 2), (2, 3)]
        assert [group.lowest for group in pending.groups] == [1, 2]
        assert [group.pvs for group in pending.groups] == [("P",), ("S",)]

    def test_device_rows_are_none_when_the_family_states_none(self):
        """A family counted by its longest list has no DeviceList rows to print."""
        pending = _pending({"Monitor": {"ChannelNames": ["P", "P", "Q"]}})
        assert pending.groups[0].device_rows == (None, None)


class TestGroupOnlyMembers:
    """Members whose every channel belongs to the group."""

    @pytest.mark.parametrize(
        ("setpoint", "pvs", "group_only_members"),
        [
            # Two devices bound by the group's PVs alone.
            pytest.param(["Q", "Q"], ("P", "Q"), 2, id="every_member_is_group_only"),
            # A device carrying one channel of its own leaves the count at one.
            pytest.param(
                ["Q", None], ("P",), 1, id="a_member_with_its_own_channel_is_not_group_only"
            ),
            # Both devices carrying a channel of their own leave the count at zero.
            pytest.param(["Q", "R"], ("P",), 0, id="no_member_is_group_only"),
            # A broadcast field binds every member to a PV the group does not own.
            pytest.param(["S"], ("P",), 0, id="a_broadcast_channel_counts_as_outside_the_group"),
        ],
    )
    def test_the_members_bound_by_the_group_alone_are_counted(
        self, setpoint, pvs, group_only_members
    ):
        pending = _pending(
            {
                "DeviceList": _rows(2),
                "Monitor": {"ChannelNames": ["P", "P"]},
                "Setpoint": {"ChannelNames": setpoint},
            }
        )
        assert pending.groups[0].pvs == pvs
        assert pending.groups[0].group_only_members == group_only_members


class TestFallbackFamilies:
    """A family without a ``DeviceList`` can pend shared PVs alone."""

    def test_a_repeated_string_pends_a_group(self):
        """One repeated string is the family's only question."""
        pending = _pending({"Monitor": {"ChannelNames": ["P", "P", "Q"]}})
        assert pending.n_devices == 3
        assert pending.rows_beyond == ()
        assert pending.unbound_devices == ()
        assert pending.groups[0].ordinals == (1, 2)


class TestCount:
    """The ``--init`` slot count: one per row, one per ordinal, one per supply."""

    def test_an_empty_family(self):
        """Nothing pending is no slot."""
        pending = _pending(
            {
                "DeviceList": _rows(2),
                "Monitor": {"ChannelNames": ["A", "B"]},
            }
        )
        assert pending.is_empty
        assert pending.count == 0

    def test_rows_and_groups_together(self):
        """Two rows and two supply groups are three slots."""
        pending = _pending(
            {
                "DeviceList": _rows(4),
                "Monitor": {"ChannelNames": ["P", "P", "Q", None, "X", "Y"]},
                "Setpoint": {"ChannelNames": ["R", "S", "S"]},
            }
        )
        assert len(pending.rows_beyond) == 2
        assert pending.unbound_devices == ()
        assert [group.ordinals for group in pending.groups] == [(1, 2), (2, 3)]
        assert pending.count == 3
        assert not pending.is_empty

    def test_rows_beyond_and_unbound_devices_never_coexist(self):
        """A list past the devices reaches them all, so no ordinal is left unbound."""
        pending = _pending(
            {
                "DeviceList": _rows(3),
                "Monitor": {"ChannelNames": ["A", "B"]},
                "Setpoint": {"ChannelNames": ["C", "D", "E", "F"]},
            }
        )
        assert pending.rows_beyond == (PendingRow("Setpoint", ("ChannelNames",), 3, "F"),)
        assert pending.unbound_devices == ()
        assert pending.count == 1

    def test_a_group_is_one_slot_however_many_pvs(self):
        """The supply is answered once per family."""
        pending = _pending(
            {
                "DeviceList": _rows(2),
                "Monitor": {"ChannelNames": ["P", "P"]},
                "Setpoint": {"ChannelNames": ["Q", "Q"]},
            }
        )
        assert len(pending.groups[0].pvs) == 2
        assert pending.count == 1
