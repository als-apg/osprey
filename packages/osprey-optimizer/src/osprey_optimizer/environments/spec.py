"""The format of an optimization environment declared in YAML, no Python.

One environment per file. A deployment's files are in its environments directory;
the service keeps the environments made in the panel in the same format
(:mod:`~osprey_optimizer.services.environment_store`)::

    name: va_vertical_orbit
    description: Vertical orbit correction with three correctors
    variables:
      SR:MAG:VCM:01:CURRENT:SP:
        readback: SR:MAG:VCM:01:CURRENT:RB
        min: -12.0
        max: 12.0
        step_size: 0.01     # required: suggestions snap to this grid
        max_step: 0.5       # optional: the largest change of one write
        units: A
    observables:
      orbit_rms_y:
        reduce: rms
        channels: ["SR:DIAG:BPM:{01..72}:POSITION:Y"]
        direction: MINIMIZE
        units: mm
    default_objective: orbit_rms_y
    presets:
      gentle:
        description: Corrector 01 only, within 1 A of where it is
        variables: [SR:MAG:VCM:01:CURRENT:SP]
        variable_overrides:
          SR:MAG:VCM:01:CURRENT:SP: {window_abs: 1.0}
        algorithm: upper_confidence_bound
        n_iterations: 30

A variable's key is its setpoint channel unless ``setpoint`` says otherwise;
its readback defaults to the setpoint. ``{01..72}`` in a channel name expands
to one channel per number, zero-padded to the width written.

A file is refused, naming the entry and the rule, unless its content passes
:func:`check_content` and every number in it is finite.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, NamedTuple

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from osprey_optimizer.models.config import Preset, VariableOverride
from osprey_optimizer.models.protocols import (
    ObservableMetadata,
    PVObservable,
    ReducedObservable,
    VariableMetadata,
)
from osprey_optimizer.models.types import Direction, require_finite, require_finite_positive

_RANGE = re.compile(r"\{(\d+)\.\.(\d+)\}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
# An environment file is operator-authored config, not data; anything this big is a mistake.
MAX_FILE_BYTES = 256 * 1024
# The measurements of one environment together read at most this many channels, and no
# channel pattern is longer than this; anything beyond is a mistake.
MAX_CHANNELS = 10_000
MAX_PATTERN_LENGTH = 256


def expand_channels(pattern: str) -> list[str]:
    """Expand every ``{a..b}`` range in ``pattern``, zero-padded to the width of ``a``.

    Several ranges expand as a product, left to right. The ranges are the ones written
    in ``pattern``: text an expansion produces is never read as a range again. A
    descending range is refused rather than silently reversed or emptied. A pattern
    longer than :data:`MAX_PATTERN_LENGTH`, or naming more than :data:`MAX_CHANNELS`
    channels, is refused before any channel is built.
    """
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise ValueError(f"a channel pattern is longer than {MAX_PATTERN_LENGTH} characters")
    literals: list[str] = []
    numbers: list[list[str]] = []
    count, end = 1, 0
    for match in _RANGE.finditer(pattern):
        first, last = match.group(1), match.group(2)
        lo, hi = int(first), int(last)
        if lo > hi:
            raise ValueError(f"Descending channel range {match.group(0)!r} in {pattern!r}")
        count *= hi - lo + 1
        if count > MAX_CHANNELS:
            raise ValueError(f"{pattern!r} names more than {MAX_CHANNELS} channels")
        literals.append(pattern[end : match.start()])
        numbers.append([f"{n:0{len(first)}d}" for n in range(lo, hi + 1)])
        end = match.end()
    tail = pattern[end:]
    return [
        "".join(part for pair in zip(literals, combination, strict=True) for part in pair) + tail
        for combination in itertools.product(*numbers)
    ]


def _check_range(entry: str, low: float, high: float, step: float) -> None:
    """Refuse an empty range, and a step that does not fit into it."""
    if low >= high:
        raise ValueError(f"{entry}: the range is empty (min {low}, max {high})")
    # isclose: a step equal to the range must not fail on rounding (0.3 - 0.1 < 0.2).
    if step > high - low and not math.isclose(step, high - low):
        raise ValueError(f"{entry}: step_size {step} is larger than the range {low} to {high}")


def _check_channel(entry: str, address: str) -> None:
    if not address.strip():
        raise ValueError(f"{entry} channel is blank")


def _record_of(address: str) -> str:
    """One spelling per record: ``ca://X``, ``X.VAL`` and ``X`` are the same setpoint."""
    return address.strip().removeprefix("ca://").removesuffix(".VAL")


def check_content(
    variables: Mapping[str, VariableMetadata],
    observables: Mapping[str, ObservableMetadata],
) -> None:
    """The content rules an environment of any origin meets.

    Raises:
        ValueError: Naming the entry and the rule it breaks.
    """
    if not variables:
        raise ValueError("an environment needs at least one knob (`variables`)")
    if not observables:
        raise ValueError("an environment needs at least one measurement (`observables`)")

    setpoints: dict[str, str] = {}
    for name, v in variables.items():
        entry = f"variable {name!r}"
        require_finite(v.min_value, label=f"{entry}: min")
        require_finite(v.max_value, label=f"{entry}: max")
        require_finite_positive(v.step_size, label=f"{entry}: step_size")
        if v.max_step is not None:
            require_finite_positive(v.max_step, label=f"{entry}: max_step")
        _check_range(entry, v.min_value, v.max_value, v.step_size)
        _check_channel(f"{entry}: setpoint", v.setpoint_pv)
        _check_channel(f"{entry}: readback", v.readback_pv)
        first = setpoints.setdefault(_record_of(v.setpoint_pv), name)
        if first != name:
            raise ValueError(
                f"variables {first!r} and {name!r} write the same setpoint ({v.setpoint_pv!r})"
            )

    for name, o in observables.items():
        entry = f"observable {name!r}"
        if o.target_value is not None:
            require_finite(o.target_value, label=f"{entry}: target_value")
        if isinstance(o, PVObservable):
            _check_channel(f"{entry}:", o.readback_pv)
        elif isinstance(o, ReducedObservable):
            for address in o.channels:
                _check_channel(f"{entry}:", address)


class VariableSpec(BaseModel):
    """One knob: a setpoint channel the optimizer writes, and where to read it back."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    setpoint: str | None = None
    readback: str | None = None
    min: float
    max: float
    step_size: float = Field(gt=0.0)
    """The finest change the optimizer makes: suggestions snap to this grid."""
    max_step: float | None = None
    """The largest change of one write. The channel limits may name a smaller one."""
    units: str = ""
    description: str = ""
    readback_tolerance: float | None = Field(default=None, ge=0.0)
    """How close the readback must come to the value written. Defaults to ``step_size``."""


class ObservableSpec(BaseModel):
    """One measurement: a single channel, or a reduction over several."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    channel: str | None = None
    reduce: Literal["rms", "mean", "max"] | None = None
    channels: list[str] | None = None
    direction: Direction = Direction.MAXIMIZE
    units: str = ""
    display_name: str = ""
    description: str = ""
    selectable_as_objective: bool = True
    target_value: float | None = None

    @model_validator(mode="after")
    def _one_source(self) -> ObservableSpec:
        if (self.channel is None) == (self.reduce is None):
            raise ValueError("an observable names either `channel`, or `reduce` with `channels`")
        if self.channel is not None and self.channels is not None:
            raise ValueError("`channels` goes with `reduce`, not with `channel`")
        if self.reduce is not None and not self.channels:
            raise ValueError("`reduce` needs a non-empty `channels` list")
        return self


class EnvironmentFile(BaseModel):
    """The whole file. Its ``name`` is the environment's name in the API."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(pattern=rf"^{_NAME.pattern}$")
    display_name: str = ""
    description: str = ""
    variables: dict[str, VariableSpec] = Field(default_factory=dict, validate_default=True)
    observables: dict[str, ObservableSpec] = Field(default_factory=dict, validate_default=True)
    default_objective: str | None = None
    settle_seconds: float = Field(default=0.0, ge=0.0)
    """Wait once at the requested point, after readbacks agree, before reading observables."""
    readback_timeout_seconds: float = Field(default=5.0, gt=0.0)
    presets: dict[str, Preset] = Field(default_factory=dict)
    """Named run setups an operator or the agent can start from."""

    @field_validator("variables")
    @classmethod
    def _has_a_knob(cls, value: dict[str, VariableSpec]) -> dict[str, VariableSpec]:
        if not value:
            raise ValueError("an environment needs at least one knob (`variables`)")
        return value

    @field_validator("observables")
    @classmethod
    def _has_a_measurement(cls, value: dict[str, ObservableSpec]) -> dict[str, ObservableSpec]:
        if not value:
            raise ValueError("an environment needs at least one measurement (`observables`)")
        return value

    @model_validator(mode="after")
    def _content(self) -> EnvironmentFile:
        # First: VariableMetadata refuses an inverted range without naming the knob.
        for name, v in self.variables.items():
            _check_range(f"variable {name!r}", v.min, v.max, v.step_size)
        # Expands the channel ranges too, so a bad range fails here.
        check_content(self.variable_metadata(), self.observable_metadata())
        return self

    @model_validator(mode="after")
    def _objective_known(self) -> EnvironmentFile:
        if self.default_objective is not None:
            spec = self.observables.get(self.default_objective)
            if spec is None:
                raise ValueError(
                    f"default_objective {self.default_objective!r} is not an observable "
                    f"(have {sorted(self.observables)})"
                )
            if not spec.selectable_as_objective:
                raise ValueError(f"default_objective {self.default_objective!r} is not selectable")
        elif not any(o.selectable_as_objective for o in self.observables.values()):
            raise ValueError("no observable is selectable as an objective")
        return self

    @model_validator(mode="after")
    def _presets_known(self) -> EnvironmentFile:
        for key, preset in self.presets.items():
            if not _NAME.fullmatch(key):
                raise ValueError(f"preset name {key!r} is not a plain identifier")
            named = [*(preset.variables or []), *preset.variable_overrides]
            unknown = sorted({n for n in named if n not in self.variables})
            if unknown:
                raise ValueError(f"preset {key!r} names unknown variable(s) {unknown}")
            for name, override in preset.variable_overrides.items():
                self._check_override(f"preset {key!r}, variable {name!r}", name, override)
            objective = preset.objective_name
            if objective is not None and not (
                objective in self.observables
                and self.observables[objective].selectable_as_objective
            ):
                raise ValueError(f"preset {key!r}: {objective!r} is not a selectable observable")
        return self

    def _check_override(self, entry: str, name: str, override: VariableOverride) -> None:
        """A preset's own numbers meet the knob's rules."""
        for field in ("window_abs", "window_fraction"):
            window = getattr(override, field)
            if window is not None:
                require_finite(window, label=f"{entry}: {field}")
        v = self.variables[name]
        _check_range(
            entry,
            v.min if override.min is None else override.min,
            v.max if override.max is None else override.max,
            # An override of the bounds alone does not restate the step.
            v.step_size if override.step_size is None else override.step_size,
        )

    def variable_metadata(self) -> dict[str, VariableMetadata]:
        """The variables in the engine's own metadata shape."""
        out: dict[str, VariableMetadata] = {}
        for name, v in self.variables.items():
            setpoint = name if v.setpoint is None else v.setpoint
            out[name] = VariableMetadata(
                min_value=v.min,
                max_value=v.max,
                units=v.units,
                description=v.description,
                setpoint_pv=setpoint,
                readback_pv=setpoint if v.readback is None else v.readback,
                step_size=v.step_size,
                max_step=v.max_step,
            )
        return out

    def observable_metadata(self) -> dict[str, ObservableMetadata]:
        """The observables in the engine's own metadata shape, channel ranges expanded."""
        out: dict[str, ObservableMetadata] = {}
        total = 0
        for name, o in self.observables.items():
            common: dict[str, object] = {
                "display_name": o.display_name,
                "description": o.description,
                "units": o.units,
                "direction": o.direction,
                "selectable_as_objective": o.selectable_as_objective,
                "target_value": o.target_value,
            }
            if o.reduce is not None:
                channels: list[str] = []
                for pattern in o.channels or []:
                    channels += expand_channels(pattern)
                    if total + len(channels) > MAX_CHANNELS:
                        raise ValueError(
                            f"the observables together name more than {MAX_CHANNELS} channels"
                            f" (reached at {name!r})"
                        )
                total += len(channels)
                out[name] = ReducedObservable.model_validate(
                    {**common, "reduce": o.reduce, "channels": channels}
                )
            else:
                assert o.channel is not None  # _one_source
                out[name] = PVObservable.model_validate({**common, "readback_pv": o.channel})
        return out

    def readback_tolerance(self, name: str) -> float:
        v = self.variables[name]
        return v.readback_tolerance if v.readback_tolerance is not None else v.step_size


def parse_environment(content: bytes) -> EnvironmentFile:
    """The environment ``content``, the bytes of an environment file, declares.

    Raises:
        ValueError: ``content`` is too large, is not YAML or breaks a rule.
    """
    if len(content) > MAX_FILE_BYTES:
        raise ValueError(f"larger than {MAX_FILE_BYTES} bytes")
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise ValueError(f"not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("does not hold a mapping")
    return EnvironmentFile.model_validate(data)


def content_revision(content: bytes) -> str:
    """The revision of an environment file holding ``content``."""
    return hashlib.sha256(content).hexdigest()


def reason_of(error: Exception) -> str:
    """Why content was refused, on one line; a validation error by its entries."""
    if isinstance(error, ValidationError):
        return "; ".join(
            ": ".join(
                part
                for part in (
                    ".".join(str(key) for key in entry["loc"]),
                    entry["msg"].removeprefix("Value error, "),
                )
                if part
            )
            for entry in error.errors()
        )
    if isinstance(error, OSError) and error.strerror:
        return error.strerror
    return " ".join(str(error).split()) or type(error).__name__


class EnvironmentOnDisk(NamedTuple):
    """One environment file as read, usable or not."""

    path: Path
    name: str | None
    """The name the file declares, also when it is unusable; ``None`` when it declares none."""
    spec: EnvironmentFile | None
    """``None`` when the file is unusable."""
    revision: str | None
    """:func:`content_revision` of the bytes read; ``None`` when they could not be read."""
    error: str | None
    """Why the file is unusable."""


def read_environment_file(path: Path) -> EnvironmentOnDisk:
    """Read one environment file once. An unusable one comes back with its reason."""
    try:
        content = _read_bytes(path)
    except OSError as e:
        return EnvironmentOnDisk(path, None, None, None, f"{path}: {reason_of(e)}")
    revision = content_revision(content)
    try:
        spec = parse_environment(content)
    except Exception as e:  # damaged content may raise anything; the reason is what is kept
        return EnvironmentOnDisk(
            path, _declared_name(content), None, revision, f"{path}: {reason_of(e)}"
        )
    return EnvironmentOnDisk(path, spec.name, spec, revision, None)


def _read_bytes(path: Path) -> bytes:
    """The file's bytes, one more than allowed at most: enough to see it is too large."""
    with path.open("rb") as file:
        return file.read(MAX_FILE_BYTES + 1)


def _declared_name(content: bytes) -> str | None:
    """The valid name content that failed to load still declares, if any."""
    if len(content) > MAX_FILE_BYTES:
        return None
    try:
        data = yaml.safe_load(content)
    except Exception:
        return None
    name = data.get("name") if isinstance(data, dict) else None
    return name if isinstance(name, str) and _NAME.fullmatch(name) else None
