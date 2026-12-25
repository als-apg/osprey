"""Each error a scenario still states under ``faults``, by model.

Everything under ``faults`` is named, whatever its form: each entry of each
model, a model that holds none, and a ``faults`` that maps no model. The
sentence says which block of ``errors``, or which other key, takes the entry as
far as its form and ``limits.yaml`` tell. A file that does not parse names none;
its reader reports it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import yaml

#: What loading a file its reader refuses raises: broken YAML, an impossible date,
#: a ``!!bool``, ``!!int`` or ``!!timestamp`` that cannot be read.
_UNREADABLE = (yaml.YAMLError, ValueError, LookupError, AttributeError)

_SCENARIOS = "simulation/scenarios"
_LIMITS = "limits.yaml"
_OLD = "faults"
#: The key a model's own errors, those of its whole lattice, were stated under.
_LATTICE = "lattice"
_FACTOR = "cal_factor"
#: The words a channel fault is stated with.
_FAULT_WORDS = ("stuck", "frozen", "disconnected", "unreachable")
#: What to do with a factor that states a sign.
_SIGN = (
    "states a negative `cal_factor`, and a factor takes no sign; under `errors.channels` state a "
    "magnet supply's as `polarity: -1` and the factor without its sign, a `cal_offset` beside it "
    "with its sign turned; any other supply takes no `polarity`, so state the factor you mean"
)
_MERGE_TAG = "tag:yaml.org,2002:merge"
_NULL_TAG = "tag:yaml.org,2002:null"
_NUMBER_TAGS = ("tag:yaml.org,2002:float", "tag:yaml.org,2002:int")


def remaining(root: Path) -> list[str]:
    """One sentence per error still under ``faults``, in file order."""
    left: list[str] = []
    limits = _limits(root)
    for path in sorted((root / _SCENARIOS).glob("*.yaml")):
        try:
            text = path.read_bytes().decode("utf-8")
            if _OLD not in text:
                continue
            top = yaml.compose(text, Loader=yaml.SafeLoader)
        except (OSError, UnicodeDecodeError, yaml.YAMLError):
            continue
        rel = path.relative_to(root).as_posix()
        left.extend(
            f"`{rel}` line {at.start_mark.line + 1}: {sentence}"
            for at, sentence in _stated(top, limits)
        )
    return list(dict.fromkeys(left))  # an aliased block is met more than once


def _limits(root: Path) -> dict[str, dict]:
    """The write limits by address; a ``limits.yaml`` that does not load holds none."""
    try:
        document = yaml.safe_load((root / _LIMITS).read_bytes().decode("utf-8"))
    except (OSError, RecursionError, *_UNREADABLE):
        return {}
    records = document.get("records") if isinstance(document, dict) else None
    return {
        record["address"]: record
        for record in (records if isinstance(records, list) else ())
        if isinstance(record, dict) and isinstance(record.get("address"), str)
    }


def _locks(limit: dict | None, value: yaml.Node) -> bool:
    """Whether a limits record leaves a setpoint of *value*'s type no value to take."""
    if limit is None:
        return False
    if value.tag in _NUMBER_TAGS:
        return limit.get("writable") is False or None in (
            limit.get("min_value"),
            limit.get("max_value"),
        )
    return limit.get("writable") is not True


def _stated(top: yaml.Node | None, limits: dict[str, dict]) -> Iterator[tuple[yaml.Node, str]]:
    """Each place under ``faults``, with what to do there."""
    for name, faults in _top(top):
        if name.value != _OLD:
            continue
        models = list(_entries(faults))
        if not models:
            yield name, _without_entries(_OLD, faults)
        for model, block in models:
            errors = list(_entries(block))
            where = f"{_OLD}.{model.value}"
            if not errors:
                yield model, _without_entries(where, block)
            for key, value in errors:
                yield key, _entry(where, model.value, key.value, value, limits)


def _without_entries(where: str, node: yaml.Node) -> str:
    if node.tag == _NULL_TAG or not node.value:
        return f"`{where}` is empty; delete it"
    return (
        f"`{where}` is not a mapping of errors; state what it means under `errors` "
        "or `overrides`, and delete it"
    )


def _entry(under: str, model: str, key: str, value: yaml.Node, limits: dict[str, dict]) -> str:
    where = f"`{key}` under `{under}`"
    if value.tag == _NULL_TAG or not value.value:
        return f"{where} states no error; delete it"
    if isinstance(value, yaml.ScalarNode):
        if value.value in _FAULT_WORDS:
            return (
                f"{where} states the channel fault `{value.value}`; list the channel under "
                f"`channel_faults.{value.value}`"
            )
        if _locks(limits.get(key), value):
            return (
                f"{where} states the bare value `{value.value}` of a setpoint `{_LIMITS}` locks, "
                "and the build refuses an override of it; delete it"
            )
        if key.endswith(f"/{_FACTOR}") and _is_negative(value):
            return f"{where} {_SIGN}"
        return (
            f"{where} states the bare value `{value.value}`; state a setpoint's value under "
            "`overrides`, by address, and an error under `errors`, as `{<field>: <value>}`"
        )
    if key == _LATTICE:
        return (
            f"{where} is an error of the whole lattice; state it under "
            f"`errors.places.<place>`, with the place that holds all of model `{model}`"
        )
    if any(field.value == "roll" for field, _ in _entries(value)):
        return (
            f"{where} states a `roll`; state a monitor's under `errors.devices.<device>`, "
            "and another element's there or under `errors.elements.<place>`"
        )
    if any(field.value == _FACTOR and _is_negative(held) for field, held in _entries(value)):
        return f"{where} {_SIGN}"
    return (
        f"{where} names its error by model; state it under `errors`, by where it sits: "
        "`channels` for an address, `devices` for a device, `elements.<place>` for one "
        "lattice element"
    )


def _is_negative(value: yaml.Node) -> bool:
    return value.tag in _NUMBER_TAGS and str(value.value).startswith("-")


def _entries(
    node: yaml.Node, inside: tuple[int, ...] = ()
) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of the mapping *node*, those it merges in with ``<<`` included.

    A mapping that merges itself, one of those *inside* names by id, adds nothing.
    """
    if id(node) in inside:
        return
    inside = (*inside, id(node))
    if isinstance(node, yaml.SequenceNode):
        for merged in node.value:
            yield from _entries(merged, inside)
    elif isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            if key.tag == _MERGE_TAG:
                yield from _entries(value, inside)
            elif isinstance(key, yaml.ScalarNode):
                yield key, value


def _top(node: yaml.Node | None) -> Iterator[tuple[yaml.ScalarNode, yaml.Node]]:
    """The entries of a file's top-level mapping; a file of another shape has none."""
    if isinstance(node, yaml.MappingNode):
        yield from _entries(node)
