"""The seed-once files a pyAML import writes when they do not exist yet.

Each opens with :data:`~osprey_facility.layers.HEADER` and is a person's from
then on; a later import never rewrites one.

* ``limits.yaml``: one record per wired setpoint, its ``min_value`` and
  ``max_value`` the static catalog's ``range`` where the catalog states one,
  ``writable`` whether the record carries what a write needs. One line per
  setpoint that is not.
* ``simulation/measurement/<model>.yaml``: the kinds the configuration's tools
  run, the arrays they name as group roles, the RF and tune instruments, and
  the step keys, each tool's own value over the import's default.
* ``identity.yaml``: the configuration's ``facility`` as the code (made an
  identifier) and as the name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from osprey_facility import source_tree
from osprey_facility.layers import HEADER
from osprey_facility.layers.pyaml.mapping import Plan

__all__ = ["IDENTITY_FILE", "LIMITS_FILE", "MEASUREMENT_DIR", "Seeded", "seed_once"]

LIMITS_FILE = source_tree.path("limits")
IDENTITY_FILE = source_tree.path("identity")
MEASUREMENT_DIR = source_tree.path("measurement")

_SETPOINT = "setpoint"


@dataclass
class Seeded:
    """What :func:`seed_once` wrote and the lines it prints."""

    written: list[Path] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


def seed_once(plan: Plan, facility_dir: Path) -> Seeded:
    """Write each seed-once file that does not exist yet.

    Args:
        plan: The mapped records.
        facility_dir: The ``facility`` directory.

    Returns:
        The files written and the lines to print.
    """
    seeded = Seeded()
    limits = facility_dir / LIMITS_FILE
    if limits.exists():
        seeded.lines.append(f"limits not seeded: {LIMITS_FILE} exists")
    else:
        records, lines = _limit_records(plan)
        if records:
            seeded.written.append(_write(limits, {"records": records}))
        seeded.lines.extend(lines)

    measurement = facility_dir / source_tree.keyed_file("measurement", plan.model)
    if not measurement.exists() and plan.kinds:
        seeded.written.append(_write(measurement, _measurement(plan)))

    identity = facility_dir / IDENTITY_FILE
    if not identity.exists():
        seeded.written.append(_write(identity, dict(plan.identity)))
    return seeded


def _limit_records(plan: Plan) -> tuple[list[dict[str, Any]], list[str]]:
    from osprey_facility.validate import missing_text, record_missing

    wired = {str(record["address"]) for record in plan.wiring}
    records: list[dict[str, Any]] = []
    lines: list[str] = []
    for address in sorted(plan.channels):
        channel = plan.channels[address]
        if channel.get("role") != _SETPOINT or address not in wired:
            continue
        record: dict[str, Any] = {"address": address}
        low, high = plan.bands.get(address, (None, None))
        if low is not None:
            record["min_value"] = low
        if high is not None:
            record["max_value"] = high
        value_type = str(channel.get("value_type") or "float")
        missing = record_missing(record, _SETPOINT, value_type)
        record["writable"] = missing == ()
        if missing:
            lines.append(f"limits not writable: {address}: {missing_text(record, missing)}")
        records.append(record)
    return records, lines


def _measurement(plan: Plan) -> dict[str, Any]:
    from osprey_facility.layers.mml.seed import TUNING

    roles = ("bpm", "hcor", "vcor", "quad", "sext")
    document: dict[str, Any] = {
        "kinds": list(plan.kinds),
        "groups": {role: plan.roles[role] for role in roles if role in plan.roles},
    }
    if plan.instruments:
        document["instruments"] = dict(sorted(plan.instruments.items()))
    document.update(TUNING)
    document.update(plan.steps)
    return document


def _write(path: Path, document: Any) -> Path:
    from osprey_connectors import yaml_loader

    text = yaml_loader.safe_dump(
        document, sort_keys=False, default_flow_style=False, allow_unicode=True, width=100
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{HEADER}\n{text}", encoding="utf-8")
    return path
