"""The sandbox script the ``pyaml_measure`` tool runs.

:func:`build_measure_script` renders one self-contained Python script for a
resolved measurement request. The script runs in the executor sandbox
(``_execution_dir`` names the run's execution folder) and:

1. refuses a measure plan that names, for the script to resolve by attribute,
   a name that is not a public identifier, or a ``StepMeasurement``
   constructor ``pyaml_cs_osprey`` does not offer; then reads the render's
   facts record of the model's pyAML view
   (``<render>/data/facility_facts.json``), copies the configuration and every
   file the record lists into the execution folder, and refuses, before any
   setpoint moves, unless the configuration's digest equals the record's and,
   when the call was approved, the approved digest, and every listed file
   equals its recorded digest; the copy is what is loaded;
2. loads the copy with pyAML and sizes the step from the view's own tool
   settings, so that no stepped setpoint's largest single write exceeds half
   its ``max_step`` (limits.yaml, converted to the hardware unit pyAML works
   in); a group stepped as one knob is first sized from the response matrix
   file the kind's plan names so the tune or chromaticity moves no more than
   under the strongest single-magnet step, and never by more than one
   magnet's step; a strength, ``max_step`` or write that is not a finite
   number, or a ``max_step`` not above zero, refuses the measurement;
3. runs the measurement through ``pyaml_cs_osprey.run_tool.run_tool``, called
   once at the top level of the script, never inside a lock the script takes
   itself; where the run steps a strength of a combined-function magnet, an
   outer ``run_tool`` call wraps it and writes every power converter of that
   magnet back to what it held, however the measurement ended: the kind's measure plan (:mod:`osprey_facility.kinds`, rendered into
   the header as ``PLAN``) is data the script interprets, never code it
   imports: which pyAML tool runs, how its step is sized, the arguments
   ``measure`` takes, the ``StepMeasurement`` constructor a unipolar or group
   stepping runs instead, and the result's shape; a completed measurement is
   saved as JSON, every array as a list;
   a run that writes shared supplies of a matrix magnet starts only on the
   preview record its call named, while every such supply still holds the
   record's starting setpoint within its settle bound; rendered as a preview
   (``pyaml_measure_preview``), the script stops here and prints
   ``OSPREY_PYAML_MEASURE_PREVIEW <json>`` with ``kind``, ``model``,
   ``view_sha256``, ``deltas`` and ``shared_supplies``, each ``{address, before,
   after, unit}``, in place of the result line;
4. prints one ``OSPREY_PYAML_MEASURE <json>`` line, also when the measurement
   stopped or an exception escaped it; the exception then ends the script.

Result line fields (JSON object):

* ``kind``, ``model``, ``sha256`` (the loaded configuration's digest),
  ``completed``, ``modulation``; ``by`` for a kind that takes it;
* ``moved``: ``[address, before]`` for every setpoint the call moved, in
  first-write order, with the value it held before the call; a non-finite
  value is spelled as Python spells it (``"nan"``, ``"inf"``, ``"-inf"``);
* ``restored``: the addresses of ``moved`` whose last write put that value
  back; every other one is where the run left it;
* ``not_restored``, present when an address of ``moved`` is not in
  ``restored``: each such address mapped to why (the run stopped before it
  was written back, the write back failed with the first line of what
  failed, or the run ended with it at another value), so the two cover
  ``moved``; a completed measurement is kept and saved all the same;
* ``resplit``, for a kind that steps magnets: ``[address, before, after]`` of
  each power converter of a combined-function magnet that held another split
  of the magnet's strengths than pyAML writes, with the value the first step
  gives it; the run writes every such power converter back at its end;
* a magnet-group or RF fit: ``deltas`` (the step of each variable:
  integrated strength for a magnet or a group, Hz for the RF) and
  ``delta_limited_by`` (the setpoint whose ``max_step`` bounded a step, or
  ``null``); a group adds ``delta_basis``, one of :data:`DELTA_BASES`;
* a chromaticity monitor's fit: ``e_delta_used``, ``rf_span_hz`` and
  ``rf_limited_by``; an RF fit: ``rf_span_hz`` and ``rf_limited_by``;
* a completed ``matrix`` or ``planes`` result: ``shape``, ``observables``
  (``[name, plane]``), ``variables`` and ``data_file``; a completed
  ``scalar`` result: the named pair and ``data_file``;
* ``missing``: ``{}`` for a completed run; for a stopped run each variable
  not measured, or the kind when none is left, mapped to the first line of
  the exception that stopped it, or ``null`` when none did;
* a refusal: ``{"kind", "refused"}`` and nothing else.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from osprey.mcp_server.python_executor.tools._pyaml_view_script import VIEW_PRELUDE, literals

__all__ = [
    "DELTA_BASES",
    "PREVIEW_TAG",
    "RESULT_TAG",
    "MeasureScript",
    "build_measure_script",
]

#: The tag of the script's one result line.
RESULT_TAG = "OSPREY_PYAML_MEASURE"

#: The tag of the one line a preview prints in its place.
PREVIEW_TAG = "OSPREY_PYAML_MEASURE_PREVIEW"

#: What sized a group step: the tune or chromaticity excursion of the strongest
#: single-magnet step, one magnet's step, or a member's ``max_step``.
DELTA_BASES = ("tune excursion", "chromaticity excursion", "magnet step", "max_step")


@dataclass(frozen=True)
class MeasureScript:
    """What the script is rendered from: a resolved request and the server's lookups.

    Attributes:
        kind: The measurement kind.
        model: The model measured.
        modulation: ``bipolar`` or ``unipolar``.
        by: ``magnet`` or ``group`` for ``trm`` and ``crm``, else ``None``.
        corrector_names: The pyAML magnet name of each corrector given, in the
            order given; ``None`` for every corrector of the view.
        render_root: The directory holding the rendered ``config.yml``.
        view_path: The configuration's path under the render, as the facts
            record states it.
        approved_view_sha256: The view digest the approval prompt showed, or
            ``None`` when nobody was asked.
        settle: Seconds waited after each setpoint change
            (``sleep_between_step``, as the measurement file states it).
        n_avg_meas: Readings averaged at each setting.
        sleep_between_meas: Seconds between two averaged readings.
        plan: The kind's measure plan, as the build rendered it into the
            model's kind block.
        shared_supplies: The supplies of the view's matrix magnets, as the
            facts record lists them.
        preview: Whether the script only computes what the measurement would
            write and prints it under :data:`PREVIEW_TAG`; it then runs
            readonly and steps nothing.
        record_supplies: The ``shared_supplies`` of the preview record the call
            named, or ``None`` when it named none.
    """

    kind: str
    model: str
    modulation: str
    by: str | None
    corrector_names: Sequence[str] | None
    render_root: str
    view_path: str
    approved_view_sha256: str | None
    settle: float
    n_avg_meas: int
    sleep_between_meas: float
    plan: Mapping[str, object]
    shared_supplies: Sequence[str] = ()
    preview: bool = False
    record_supplies: Sequence[Mapping[str, object]] | None = None


def build_measure_script(script: MeasureScript) -> str:
    """Render the measurement script.

    Args:
        script: The request and the server's lookups.

    Returns:
        Python source for the executor sandbox; every value is embedded as a
        JSON literal ahead of a fixed body.
    """
    names: Mapping[str, object] = {
        "KIND": script.kind,
        "MODEL": script.model,
        "MODULATION": script.modulation,
        "BY": script.by,
        "CORRECTORS": None if script.corrector_names is None else list(script.corrector_names),
        "RENDER_ROOT": script.render_root,
        "VIEW_PATH": script.view_path,
        "APPROVED_VIEW": script.approved_view_sha256,
        "SETTLE": float(script.settle),
        "N_AVG_MEAS": int(script.n_avg_meas),
        "SLEEP_BETWEEN_MEAS": float(script.sleep_between_meas),
        "RESULT_TAG": PREVIEW_TAG if script.preview else RESULT_TAG,
        "DELTA_BASES": list(DELTA_BASES),
        "PLAN": dict(script.plan),
        "SHARED": [str(address) for address in script.shared_supplies],
        "PREVIEW": bool(script.preview),
        "RECORD_SUPPLIES": (
            None
            if script.record_supplies is None
            else [dict(row) for row in script.record_supplies]
        ),
    }
    header = "# pyaml_measure: generated by osprey; every value below is a JSON literal.\n"
    return header + literals(names) + _BODY


_BODY = (
    VIEW_PRELUDE
    + r'''
import shutil
import signal

from pyaml_cs_osprey.measure import StepMeasurement
from pyaml_cs_osprey.run_tool import run_tool

MAGNET_STEP = DELTA_BASES[2]
MAX_STEP = DELTA_BASES[3]
TIE_ULPS = 4
BISECTIONS = 200


def positive_bound(value, what):
    """Half a ``max_step``, refusing unless the max_step is a finite number above zero."""
    bound = finite(value, f"the max_step of {what}")
    if bound <= 0.0:
        refuse(f"the max_step of {what} is not above zero: {bound!r}")
    return 0.5 * bound


def max_step(reference, owner):
    """The setpoint's max_step in the unit pyAML works in, or None."""
    limits = osprey.runtime.channel_limits(reference.address)
    try:
        return units.max_step_si(getattr(limits, "max_step", None), reference)
    except units.UnitError as exc:
        refuse(f"{owner}: {exc}")


def supplies_of(magnet):
    """(model, references) of a magnet: every power converter a set of its strength writes.

    A magnet of its own has one. A strength of a combined-function magnet is
    set through the magnet's model, which writes every one of its devices on
    each set: the channels of the other strengths, or the shared supplies.
    """
    model = magnet.model
    devices = list(model.get_device_names())
    if not devices or any(device is None for device in devices):
        refuse(f"cannot tell which power converters of {magnet.get_name()} its strength moves")
    return model, [parse_reference(device) for device in devices]


#: address -> [device, the SI value its setpoint held before the run, its reference]:
#: every power converter of a combined-function magnet the run steps.
HELD = {}
#: [address, before, after] of each such power converter the first step re-splits.
RESPLIT = []
#: {address, before, after, unit} of every shared supply the run writes, moved or not:
#: what a preview record holds and the approval prompt shows.
SUPPLIES = []


def hold_supplies(holder, magnets):
    """Note what every power converter of the combined-function magnets stepped holds now.

    pyAML sets one strength of such a magnet by writing every device of its
    model: the channels of the other strengths at the strengths they hold, or
    every shared supply at the smallest currents that give the strengths. The
    second replaces whatever split of those strengths the supplies held, so
    the run notes each setpoint before any write and writes it back when it
    ends, however it ends. ``RESPLIT`` lists the supplies the first step
    moves to pyAML's split, with the value each holds and the one it gets.
    """
    for magnet in magnets:
        model, references = supplies_of(magnet)
        if len(references) < 2:
            continue
        name = magnet.get_name()
        fresh = [reference for reference in references if reference.address not in HELD]
        if not fresh:
            continue
        accessor = getattr(magnet.strength, "bind", None)
        if accessor is None:
            refuse(f"cannot tell which strength of its magnet {name} is")
        strengths = np.asarray(accessor.get(), dtype=float)
        targets = np.asarray(model.compute_hardware_values(strengths), dtype=float)
        present = present_values(references, name)
        for reference, device_name, now, target in zip(
            references, model.get_device_names(), present, targets
        ):
            if reference.address in HELD:
                continue
            device = holder.get_device_access(device_name)
            HELD[reference.address] = [device, now, reference]
            after = finite(float(target), f"the hardware value of {reference.address}")
            try:
                row = [
                    reference.address,
                    units.to_native(now, reference),
                    units.to_native(after, reference),
                ]
            except units.UnitError as exc:
                refuse(f"{name}: {exc}")
            if reference.address in SHARED:
                if max_step(reference, name) is None:
                    refuse(
                        f"{reference.address} has no max_step; a step of {name} writes "
                        "every shared supply of its magnet, and each needs one"
                    )
                SUPPLIES.append(
                    dict(zip(("address", "before", "after"), row), unit=reference.unit or "")
                )
            if not math.isclose(after, now, rel_tol=1e-9, abs_tol=1e-9 * float(np.max(np.abs(targets)))):
                RESPLIT.append(row)


def bind_record():
    """Hold a run that writes shared supplies to the preview record its call named.

    The approval prompt shows the record's numbers, so the run starts only
    while each supply still holds the record's ``before`` and the split the
    run computes for it is the record's ``after``, each within the supply's
    settle bound.
    """
    if PREVIEW:
        if not SUPPLIES:
            refuse("this measurement writes no shared supply and needs no preview; run pyaml_measure")
        return
    if not SUPPLIES:
        if RECORD_SUPPLIES is not None:
            refuse("this measurement writes no shared supply; run it without a record")
        return
    if RECORD_SUPPLIES is None:
        names = ", ".join(row["address"] for row in SUPPLIES)
        refuse(
            f"this measurement writes the shared supplies {names}; "
            "run pyaml_measure_preview and pass its record"
        )
    held = {row["address"]: finite(row["before"], f"the setpoint {row['address']}") for row in RECORD_SUPPLIES}
    if sorted(held) != sorted(row["address"] for row in SUPPLIES):
        refuse("the preview record is of other shared supplies than this measurement writes")
    units_shown = {row["address"]: row.get("unit") or "" for row in RECORD_SUPPLIES}
    if any(units_shown[row["address"]] != row["unit"] for row in SUPPLIES):
        refuse("the preview record states another unit for a shared supply than its channel has")
    bounds = bounds_of(held)
    moved = [
        f"{row['address']} reads {row['before']!r}, the record started from {held[row['address']]!r}"
        for row in SUPPLIES
        if not agrees(bounds, row["address"], held[row["address"]], row["before"])
    ]
    if moved:
        refuse("the machine moved since the preview was computed: " + "; ".join(moved))
    shown = {row["address"]: finite(row["after"], f"the setpoint {row['address']}") for row in RECORD_SUPPLIES}
    disagree = [
        f"{row['address']} would be written {row['after']!r}, the record shows {shown[row['address']]!r}"
        for row in SUPPLIES
        if not agrees(bounds, row["address"], shown[row["address"]], row["after"])
    ]
    if disagree:
        refuse("the record's setpoints are not what the first step writes: " + "; ".join(disagree))


#: address -> first line of what failed, for each supply put-back could not write.
NOT_RESTORED = {}


def put_back():
    """Write every held power converter back to what it held before the run.

    Runs to its end: each supply is tried whatever the others did,
    one that cannot be written is noted in ``NOT_RESTORED``, and an interrupt
    that arrives meanwhile is held and delivered once all were tried.
    """
    pending = []
    try:
        previous = signal.signal(signal.SIGINT, lambda number, frame: pending.append(number))
    except ValueError:
        previous = None
    try:
        for address, (device, value, _reference) in HELD.items():
            try:
                device.set(value)
            except Exception as exc:
                NOT_RESTORED[address] = first_line(exc)
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    if pending:
        signal.raise_signal(signal.SIGINT)


def run_and_put_back(method, recorder, arguments):
    """Run the measurement, then write the held power converters back, however it ended.

    The writes go out inside one outer ``run_tool`` call, so the run reports
    them: ``restored`` names each power converter that is back.
    """
    if not HELD:
        return run_tool(method, callback=recorder, **arguments)
    inner = {}

    def measure_then_put_back():
        try:
            inner["run"] = run_tool(method, callback=recorder, **arguments)
        finally:
            put_back()

    outer = run_tool(measure_then_put_back)
    return type(outer)(
        completed=inner["run"].completed, moved=outer.moved, restored=outer.restored
    )


def writes_of(magnet, model, references):
    """A function of the magnet's strength: the hardware value pyAML writes on each reference.

    For a strength of a combined-function magnet the other strengths are held
    at their present values, as pyAML holds them when it sets one.
    """
    if len(references) == 1:
        held, index = np.zeros(1), 0
    else:
        accessor = magnet.strength
        bind, index = getattr(accessor, "bind", None), getattr(accessor, "idx", None)
        if bind is None or not isinstance(index, int):
            refuse(f"cannot tell which strength of its magnet {magnet.get_name()} is")
        held = np.asarray(bind.get(), dtype=float).copy()
        for value in held:
            finite(value, f"a strength of the magnet of {magnet.get_name()}")

    def at(value):
        strengths = held.copy()
        strengths[index] = value
        natives = np.asarray(model.compute_hardware_values(strengths), dtype=float)
        if natives.shape != (len(references),):
            refuse(f"the model of {magnet.get_name()} does not give one value per power converter")
        return [
            finite(float(native), f"the hardware value of {reference.address}")
            for native, reference in zip(natives, references)
        ]

    return at


def present_values(references, owner):
    """The value each reference's setpoint holds now, in the unit pyAML works in."""
    readings = osprey.runtime.read_channels([reference.address for reference in references])
    values = []
    for reading, reference in zip(readings, references):
        number = finite(reading, f"the setpoint {reference.address}")
        try:
            values.append(units.to_si(number, reference))
        except units.UnitError as exc:
            refuse(f"{owner}: {exc}")
    return values


def largest_writes(at, strength, delta, references, present=None):
    """The hardware move of the largest single write a step of ``delta`` takes, per reference.

    ``present`` is what each setpoint holds now; given, the run also writes
    the value the present strength gives and, at its end, the present value
    back, so the largest move between any two of those counts. Every hardware
    value and every move is finite, or the step is refused.
    """
    if MODULATION == "bipolar":
        first, second = at(strength + 0.5 * delta), at(strength - 0.5 * delta)
    else:
        first, second = at(strength + delta), at(strength)
    moves = [abs(a - b) for a, b in zip(first, second)]
    if present is not None:
        rest = at(strength)
        moves = [
            max(values) - min(values) for values in zip(first, second, rest, present)
        ]
    return [
        finite(move, f"the largest write of {reference.address}")
        for move, reference in zip(moves, references)
    ]


def fit_member(magnet, delta):
    """The step, no larger than ``delta``, whose largest write is within half max_step.

    Every power converter the step writes is held to half its own max_step:
    the one setpoint of a magnet of its own, each device of a combined-function
    magnet's model for one of its strengths. For those the move from what each
    device holds now counts as well; a shared supply with no max_step has
    refused the run before (:func:`hold_supplies`).

    Returns ``(step, address)``: ``address`` names the setpoint when its
    max_step shrank the step, else ``None``. The strength, the bound and every
    write compared are finite numbers, or the step is refused.
    """
    model, references = supplies_of(magnet)
    name = magnet.get_name()
    what = references[0].address if len(references) == 1 else name
    bounds = []
    for at, reference in enumerate(references):
        limit = max_step(reference, name)
        if limit is not None:
            bounds.append((at, reference.address, positive_bound(limit, reference.address)))
    if not bounds and len(references) == 1:
        return delta, None
    strength = finite(magnet.strength.get(), f"the strength of {what}")
    writes = writes_of(magnet, model, references)
    present = present_values(references, name) if len(references) > 1 else None
    if not bounds:
        return delta, None

    def over(step):
        """The first setpoint a step of ``step`` moves past its bound, or ``None``."""
        moves = largest_writes(writes, strength, step, references, present)
        for at, address, bound in bounds:
            if moves[at] > bound:
                return address
        return None

    limited_by = over(delta)
    if limited_by is None:
        return delta, None
    if present is not None and over(0.0) is not None:
        refuse(
            f"the power converters of {name} hold another split of its magnet's strengths "
            f"than pyAML writes; setting a strength would move {over(0.0)} by more than half "
            "its max_step"
        )
    low, high = 0.0, abs(delta)
    for _ in range(BISECTIONS):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        address = over(math.copysign(middle, delta))
        if address is not None:
            high, limited_by = middle, address
        else:
            low = middle
    if low <= 0.0:
        refuse(f"no step of {limited_by} stays within half its max_step")
    return math.copysign(low, delta), limited_by


def fit_common(delta, magnets):
    """One step for every magnet: the smallest of their fits, and the setpoint that bound it."""
    fitted, limited_by = float(delta), None
    for magnet in magnets:
        step, address = fit_member(magnet, fitted)
        if address is not None:
            fitted, limited_by = step, address
    return fitted, limited_by


def group_step(group, delta, array, copy_dir):
    """The group step by the excursion rule, the one-magnet clamp and half max_step.

    ``group`` is the plan's group stepping: the response matrix file it sizes
    the step from and the basis an excursion-sized step is named by.

    Returns ``(step, basis, limited_by)``.
    """
    name = group["matrix_file"]
    path = copy_dir / name
    if not path.is_file():
        refuse(f"{KIND} by group needs {name}, which the pyAML view of {MODEL} does not have")
    matrix = json.loads(path.read_text(encoding="utf-8"))
    rows = np.asarray(matrix["matrix"], dtype=float)
    columns = {str(n): rows[:, j] for j, n in enumerate(matrix["variable_names"])}
    members = list(array)
    missing = [m.get_name() for m in members if m.get_name() not in columns]
    if missing:
        refuse(f"{name} has no column for {', '.join(missing)}")
    strongest = max(float(np.linalg.norm(column)) for column in columns.values())
    if strongest == 0.0:
        refuse(f"{name} gives no single magnet of {MODEL} a response")
    total = float(np.linalg.norm(sum(columns[m.get_name()] for m in members)))
    magnet_step = abs(float(delta))
    excursion = magnet_step * strongest / total if total > 0.0 else math.inf
    if excursion <= magnet_step + TIE_ULPS * math.ulp(magnet_step):
        step, basis = min(excursion, magnet_step), group["basis"]
    else:
        step, basis = magnet_step, MAGNET_STEP
    step = math.copysign(step, float(delta))
    fitted, limited_by = fit_common(step, members)
    if limited_by is not None:
        basis = MAX_STEP
    return fitted, basis, limited_by


def rf_reference(rf):
    if getattr(rf, "masterclock", None) is None:
        refuse("the RF plant has no master-clock channel to step")
    return parse_reference(rf.masterclock)


def fit_rf_span(span_hz, reference):
    """The RF span, in Hz, whose largest write is within half max_step, and the bound's address."""
    limits = osprey.runtime.channel_limits(reference.address)
    limit = getattr(limits, "max_step", None)
    if limit is None:
        return span_hz, None
    bound = positive_bound(limit, reference.address)
    try:
        native = units.to_native(span_hz, reference)
    except units.UnitError as exc:
        refuse(f"{reference.address}: {exc}")
    write = abs(finite(native, f"the RF write of {reference.address}"))
    if write <= bound:
        return span_hz, None
    return span_hz * bound / write, reference.address


def fit_monitor(monitor):
    """Fit the chromaticity monitor's momentum step to half the RF max_step."""
    alphac = getattr(monitor, "_alphac", None)
    if alphac is None:
        refuse("no momentum compaction factor (alphac) to size the RF step")
    steps = int(getattr(monitor, "n_step", 0) or 0)
    if steps < 2:
        refuse("the chromaticity monitor needs n_step of at least 2")
    reference = rf_reference(monitor.rf_plant)
    f0 = float(monitor.rf_plant.frequency.get())
    e_delta = abs(float(monitor.e_delta))
    half = abs(float(alphac) * f0 * e_delta)
    widest = half * max(1.0, 2.0 / (steps - 1))
    fitted, limited_by = fit_rf_span(widest, reference)
    if limited_by is not None:
        e_delta *= fitted / widest
    monitor.e_delta = e_delta
    if abs(float(monitor.max_e_delta)) < e_delta:
        monitor.max_e_delta = 2.0 * e_delta
    return {
        "e_delta_used": e_delta,
        "rf_span_hz": 2.0 * abs(float(alphac) * f0 * e_delta),
        "rf_limited_by": limited_by,
    }


class Recorder:
    """Names each variable a run finished, so a stopped run reports what is left."""

    def __init__(self):
        self.done = []

    def __call__(self, action, data):
        if isinstance(data, dict) and "idx" in data:
            name = data.get("magnet", data.get("group"))
            if name is not None and ("dtune" in data or "dchroma" in data or "group" in data):
                if action.name == "RESTORE" and name not in self.done:
                    self.done.append(name)
        return True


def split_label(name):
    """``[name, plane]`` of a ``<name>.<plane>`` label, the plane empty when it has none."""
    head, dot, tail = name.rpartition(".")
    return [head, tail] if dot else [name, ""]


def observables(measured, holder, bpm_array):
    """The rows' labels as pyAML gives them; the parser judges their planes."""
    names = list(measured.get("observable_names") or [])
    planes = measured.get("observable_planes")
    if planes:
        return [[str(n), str(p)] for n, p in zip(names, planes)]
    if names:
        return [split_label(str(n)) for n in names]
    bpms = list(holder.diagnostic.bpm.get_array(bpm_array).names())
    return [[n, "x"] for n in bpms] + [[n, "y"] for n in bpms]


def value(token, values, tool):
    """A plan argument: ``$<word>`` a request value, ``@<name>`` the tool's attribute."""
    if isinstance(token, str) and token.startswith("$"):
        return values[token[1:]]
    if isinstance(token, str) and token.startswith("@"):
        return getattr(tool, token[1:])
    return token


def arguments(spec, values, tool):
    return {key: value(token, values, tool) for key, token in (spec or {}).items()}


def step_values(step, values):
    """The request values a fitted ``step`` adds."""
    return {**values, "step": step, "half_step": 0.5 * step, "negative_step": -step}


def plan_names():
    """Every name ``PLAN`` resolves on a pyAML object by attribute."""
    names = []
    if "attribute" in PLAN["tool"]:
        names.append(PLAN["tool"]["attribute"])
    for key in ("bpm_array", "rf_plant", "delta", "monitor", "scalar"):
        if PLAN.get(key):
            names.append(PLAN[key])
    magnets = PLAN.get("magnets") or {}
    names.extend(magnets.get("members") or [])
    if "array" in magnets:
        names.append(magnets["array"])
    for part in (PLAN, *(PLAN.get(name) or {} for name in ("bipolar", "unipolar", "group"))):
        for token in (part.get("kwargs") or {}).values():
            if isinstance(token, str) and token.startswith("@"):
                names.append(token[1:])
    return names


def public_name(name):
    return isinstance(name, str) and name.isidentifier() and not name.startswith("_")


def check_plan():
    """Refuse a plan naming an attribute that is not public, or a factory pyaml_cs_osprey lacks.

    The plan is data the build rendered; it is checked here, before any tool is
    touched, because the script resolves its names with ``getattr``.
    """
    for name in plan_names():
        if not public_name(name):
            refuse(f"the measure plan of {KIND} names attribute {name}, which is not a public name")
    for part in ("bipolar", "unipolar", "group"):
        factory = (PLAN.get(part) or {}).get("factory")
        if factory is not None and not (
            public_name(factory) and callable(getattr(StepMeasurement, factory, None))
        ):
            refuse(
                f"the measure plan of {KIND} names StepMeasurement.{factory}, which "
                "pyaml_cs_osprey does not offer"
            )


def plan(holder, copy_dir):
    """The method to run, its arguments, the variables, the result's step fields, the BPM array.

    Interprets ``PLAN``, the kind's measure plan: which tool runs, how its step
    is fitted, what ``measure`` or a ``StepMeasurement`` constructor is handed.
    """
    fields = {}
    source = PLAN["tool"]
    if "monitor" in source:
        tool = holder.tool.get(source["monitor"])
    else:
        tool = getattr(holder.tool, source["attribute"])
    bpm_array = getattr(tool, PLAN["bpm_array"]) if PLAN.get("bpm_array") else None
    values = {
        "settle": SETTLE,
        "n_avg_meas": N_AVG_MEAS,
        "sleep_between_meas": SLEEP_BETWEEN_MEAS,
    }
    stepping = PLAN.get(MODULATION) or {}
    if PLAN["fit"] == "monitor":
        fields.update(fit_monitor(tool))
        call = (tool.measure, arguments(PLAN.get("kwargs"), values, tool))
        return tool, call, [KIND], fields, bpm_array
    if PLAN["fit"] == "rf":
        plant = getattr(tool, PLAN["rf_plant"])
        reference = rf_reference(holder.rf.get(plant))
        span, limited_by = fit_rf_span(float(getattr(tool, PLAN["delta"])), reference)
        fields.update(
            deltas={plant: span},
            delta_limited_by=limited_by,
            rf_span_hz=span,
            rf_limited_by=limited_by,
        )
        variables = list(fields["deltas"])
        return run(holder, tool, stepping, step_values(span, values), variables, fields, bpm_array)
    if PLAN.get("monitor"):
        fields.update(fit_monitor(getattr(tool, PLAN["monitor"])))
    magnets = PLAN["magnets"]
    delta = float(getattr(tool, PLAN["delta"]))
    if "members" in magnets:
        array_name = None
        members = {m.get_name(): m for name in magnets["members"] for m in getattr(tool, name)}
    else:
        array_name = getattr(tool, magnets["array"])
        members = {m.get_name(): m for m in holder.magnet.get_array(array_name)}
    if BY == "group":
        group = PLAN.get("group")
        if not group:
            refuse(f"{KIND} cannot be stepped by group")
        hold_supplies(holder, members.values())
        step, basis, limited_by = group_step(group, delta, list(members.values()), copy_dir)
        fields.update(resplit=RESPLIT)
        fields.update(deltas={array_name: step}, delta_limited_by=limited_by, delta_basis=basis)
        stepped = {**step_values(step, values), "groups": [array_name]}
        factory = step_factory(group["factory"])
        measurement = factory(holder, **arguments(group["kwargs"], stepped, tool))
        return measurement, (measurement.measure, {}), [array_name], fields, bpm_array
    names = list(members) if CORRECTORS is None or not PLAN.get("named") else list(CORRECTORS)
    unknown = [name for name in names if name not in members]
    if unknown:
        refuse(f"not a corrector of the pyAML view of {MODEL}: {', '.join(unknown)}")
    hold_supplies(holder, [members[name] for name in names])
    fields.update(resplit=RESPLIT)
    if stepping.get("per_member"):
        deltas, limited_by = {}, None
        for name in names:
            step, address = fit_member(members[name], delta)
            deltas[name] = step
            limited_by = address if address is not None else limited_by
        step = delta
    else:
        step, limited_by = fit_common(delta, [members[name] for name in names])
        deltas = {name: step for name in names}
    fields.update(deltas=deltas, delta_limited_by=limited_by)
    stepped = {**step_values(step, values), "names": names, "deltas": [deltas[n] for n in names]}
    return run(holder, tool, stepping, stepped, names, fields, bpm_array)


def step_factory(name):
    """The ``StepMeasurement`` constructor a plan names."""
    return getattr(StepMeasurement, name)


def run(holder, tool, stepping, values, variables, fields, bpm_array):
    """The pyAML tool's own ``measure`` or the plan's ``StepMeasurement``, and its arguments."""
    if stepping.get("factory"):
        measurement = step_factory(stepping["factory"])(
            holder, **arguments(stepping.get("kwargs"), values, tool)
        )
        return measurement, (measurement.measure, {}), variables, fields, bpm_array
    if stepping.get("set_delta"):
        setattr(tool, PLAN["delta"], values["step"])
    call = (tool.measure, arguments(stepping.get("kwargs"), values, tool))
    return tool, call, variables, fields, bpm_array


# Stand-in until pyAML's MeasurementTool.save writes numpy arrays and scalars as JSON; plain() and save() go with it.
def plain(value):
    """A numpy value as the JSON value it holds."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not a measurement value")


def save(tool, path):
    """Write the tool's latest measurement to ``path`` as JSON, arrays as lists."""
    path.write_text(json.dumps(tool.latest_measurement, indent=4, default=plain), encoding="utf-8")


def json_value(value):
    """A recorded setpoint value as JSON: a finite number, else its spelling."""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return value if math.isfinite(number) else repr(number)
    return str(value)


def pairs(moved):
    """``[address, before]`` for every setpoint the call moved, in first-write order."""
    return [[str(address), json_value(before)] for address, before in moved.items()]


def first_line(exc):
    """The first non-blank line of an exception, else its type's name."""
    for line in str(exc).splitlines():
        if line.strip():
            return line.strip()
    return type(exc).__name__


def missing(variables, recorder, text):
    """Each variable not yet measured when the plan says so, else the kind, mapped to ``text``."""
    if PLAN["missing"] == "variables":
        left = [name for name in variables if name not in recorder.done]
        if left:
            return dict.fromkeys(left, text)
    return {KIND: text}


def note_not_restored(result):
    """Add ``not_restored`` to a result: each address of ``moved`` that is not back, with why."""
    back = set(result["restored"])
    left = {}
    for address in [*(address for address, _before in result["moved"]), *NOT_RESTORED]:
        if address in back or address in left:
            continue
        if address in NOT_RESTORED:
            left[address] = f"the write back failed: {NOT_RESTORED[address]}"
        elif result["completed"]:
            left[address] = "the run ended with it at another value"
        else:
            left[address] = "the run stopped before it was written back"
    if left:
        result["not_restored"] = left


def main():
    root = execution_root()
    try:
        check_plan()
        copy, digest = copy_view(root)
        holder = Accelerator.load(str(copy)).live
        tool, (method, arguments), variables, fields, bpm_array = plan(holder, copy.parent)
        bind_record()
    except Refused as refusal:
        print(RESULT_TAG, json.dumps({"kind": KIND, "refused": str(refusal)}), flush=True)
        return
    if PREVIEW:
        preview = {
            "kind": KIND,
            "model": MODEL,
            "view_sha256": digest,
            "deltas": fields.get("deltas") or {},
            "shared_supplies": SUPPLIES,
        }
        print(RESULT_TAG, json.dumps(preview), flush=True)
        return
    result = {"kind": KIND, "model": MODEL, "sha256": digest, "modulation": MODULATION}
    if BY is not None:
        result["by"] = BY
    result.update(fields)

    recorder = Recorder()
    try:
        run = run_and_put_back(method, recorder, arguments)
    except BaseException as exc:
        result.update(
            completed=False,
            moved=pairs(getattr(exc, "moved_setpoints", None) or {}),
            restored=list(getattr(exc, "restored_setpoints", None) or ()),
            missing=missing(variables, recorder, first_line(exc)),
        )
        note_not_restored(result)
        print(RESULT_TAG, json.dumps(result), flush=True)
        raise

    result["completed"] = run.completed
    result["moved"] = pairs(run.moved)
    result["restored"] = list(run.restored)
    note_not_restored(result)
    if not run.completed:
        result["missing"] = missing(variables, recorder, None)
        print(RESULT_TAG, json.dumps(result), flush=True)
        return
    result["missing"] = {}
    data_file = root / f"pyaml_measure_{KIND}.json"
    save(tool, data_file)
    result["data_file"] = str(data_file)
    measured = tool.latest_measurement
    if PLAN["result"] == "scalar":
        result[PLAN["scalar"]] = [float(x) for x in getattr(tool, PLAN["scalar"]).get()]
    elif PLAN["result"] == "planes" and "matrix" not in measured:
        response = np.concatenate([np.ravel(measured[plane]) for plane in PLAN["planes"]])
        result["shape"] = [int(response.size), 1]
        result["observables"] = observables({}, holder, bpm_array)
        result["variables"] = list(fields["deltas"])
    else:
        matrix = np.asarray(measured["matrix"], dtype=float)
        result["shape"] = list(matrix.shape)
        result["observables"] = observables(measured, holder, bpm_array)
        result["variables"] = list(measured.get("variable_names") or variables)
    print(RESULT_TAG, json.dumps(result), flush=True)


main()
'''
)
