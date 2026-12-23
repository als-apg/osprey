"""Read an Open XAL ``.xdxf`` deck into frozen records.

There is one s coordinate: the deck's own. A top-level sequence starts at its
``pos``; a nested sequence starts at its parent's start plus its own ``pos``; a
node's ``pos`` is its centre, measured from the start of the sequence that
holds it. A node's ``s`` attribute, where a deck writes one, is not read.
Branching decks stay well defined: two branches that leave the same sequence
simply share a start s.

A path is a combo-sequence id, a sequence id, or an ordered list of sequence
ids. Only the elements on the resolved path are refused: an element type no
engine models is read as ``opaque`` anywhere in the deck, and refused only
when it has a length and lies on the path asked for.

Units are the deck's own: positions and lengths in m, magnet fields as the
deck's ``dfltMagFld`` (T/m for quadrupoles, T for correctors), cavity
frequency in MHz, BPM frequency in Hz, cavity phase in degrees.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as _field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from osprey_facility.errors import FacilityBuildError

#: Element kinds. A cavity's kind is ``RF_GAP``, ``DTL_TANK`` or ``FIELD_MAP``.
QUADRUPOLE = "quadrupole"
BEND = "bend"
HCORRECTOR = "hcorrector"
VCORRECTOR = "vcorrector"
BPM = "bpm"
RF_GAP = "rf_gap"
DTL_TANK = "dtl_tank"
FIELD_MAP = "field_map"
MARKER = "marker"
OPAQUE = "opaque"

#: Deck node types read as a modelled kind; correctors are read by orientation.
_NODE_KINDS: Mapping[str, str] = {
    "Q": QUADRUPOLE,
    "QH": QUADRUPOLE,
    "QV": QUADRUPOLE,
    "PQ": QUADRUPOLE,
    "D": BEND,
    "DH": BEND,
    "DV": BEND,
    "DCH": HCORRECTOR,
    "DCV": VCORRECTOR,
    "BPM": BPM,
    "RG": RF_GAP,
    "RFM": FIELD_MAP,
    "marker": MARKER,
}

#: A corrector of deck type ``DC`` takes its plane from ``steerer@orientation``.
_ORIENTED_CORRECTOR = "DC"
_ORIENTATIONS: Mapping[str, str] = {"horizontal": HCORRECTOR, "vertical": VCORRECTOR}

#: How far apart, in m, the end of one sequence and the start of the next may be.
CONTIGUITY_TOLERANCE_M = 1e-6

#: A deck as a caller names it.
DeckPath = str | os.PathLike[str]

#: A path as the settings name it.
PathSetting = str | Sequence[str]

_EMPTY: Mapping[str, Mapping[str, str]] = MappingProxyType({})


@dataclass(frozen=True)
class Element:
    """One node of the deck, placed in deck s.

    Attributes:
        id: The node's id.
        kind: One of the module's kinds; ``opaque`` for a type no engine models.
        deck_type: The node's ``type`` as the deck writes it.
        s: The node's centre in deck s.
        length: The node's length; 0 for a corrector, which acts thin at its
            centre even where it shares its place with a quadrupole.
        sequence: The id of the top-level sequence that holds the node.
        cavity: The id of the cavity a gap or field map belongs to, else None.
        aperture: ``(x, y)`` from the node's ``aperture``, else None.
        field: The node's ``dfltMagFld`` for magnets and correctors, else None.
        frequency: A BPM's ``bpm@frequency``, else None.
        parameters: Every attribute of each child of the node's
            ``attributes`` block, by child tag, as the deck writes it.
    """

    id: str
    kind: str
    deck_type: str
    s: float
    length: float
    sequence: str
    cavity: str | None = None
    aperture: tuple[float, float] | None = None
    field: float | None = None
    frequency: float | None = None
    parameters: Mapping[str, Mapping[str, str]] = _field(default_factory=lambda: _EMPTY)

    @property
    def s_entrance(self) -> float:
        """The deck s where the element begins."""
        return self.s - self.length / 2


@dataclass(frozen=True)
class Gap:
    """One accelerating gap of a cavity.

    Attributes:
        id: The gap node's id.
        s: The gap centre in deck s.
        length: ``rfgap@length``.
        amp_factor: ``rfgap@ampFactor``.
        phase_factor: ``rfgap@phaseFactor``.
        ttf_coeffs: ``rfgap@ttfCoeffs``, empty where the deck gives none.
    """

    id: str
    s: float
    length: float
    amp_factor: float
    phase_factor: float
    ttf_coeffs: tuple[float, ...]


@dataclass(frozen=True)
class Cavity:
    """An RF cavity: a nested sequence carrying an ``rfcavity`` block.

    Attributes:
        id: The cavity sequence's id.
        kind: ``rf_gap`` (thin gaps), ``dtl_tank`` or ``field_map``.
        sequence: The id of the top-level sequence that holds the cavity.
        s: The cavity's start in deck s.
        length: The cavity sequence's length.
        frequency: ``rfcavity@freq``.
        amp: ``rfcavity@amp``.
        phase: ``rfcavity@phase``.
        amp_factor: ``rfcavity@ampFactor``.
        gaps: The cavity's gaps in deck-s order; empty for a field-map cavity.
        field_map_file: ``fieldmap@fieldMapFile`` of the cavity's field map,
            as the deck names it, for a field-map cavity only.
    """

    id: str
    kind: str
    sequence: str
    s: float
    length: float
    frequency: float
    amp: float
    phase: float
    amp_factor: float
    gaps: tuple[Gap, ...]
    field_map_file: str | None


@dataclass(frozen=True)
class DeckSequence:
    """A top-level sequence and every element it holds, nested ones included.

    Attributes:
        id: The sequence's id.
        s: Its start in deck s.
        length: Its length.
        elements: Its elements ordered by centre s; deck order on ties.
    """

    id: str
    s: float
    length: float
    elements: tuple[Element, ...]

    @property
    def end(self) -> float:
        """The deck s where the sequence ends."""
        return self.s + self.length


@dataclass(frozen=True)
class ComboSequence:
    """A named, ordered list of sequence ids.

    Attributes:
        id: The combo sequence's id.
        sequences: The ids it lists, in order.
    """

    id: str
    sequences: tuple[str, ...]


class ElementStop(FacilityBuildError):
    """An element a build cannot use: absent, named twice, or not modellable.

    Attributes:
        element: The element's id.
        count: How often the deck holds it: 0 when absent, above 1 when on
            more than one sequence; 1 when it is held once but not modellable.
    """

    def __init__(
        self,
        deck: DeckPath,
        element: str,
        count: int,
        *,
        record_id: str | None = None,
        record_kind: str = "element",
        detail: str | None = None,
        remedy: str | None = None,
    ) -> None:
        if detail is None:
            if count == 0:
                detail = f"element {element} is not in the deck"
                remedy = remedy or "name an element the deck holds"
            else:
                detail = f"element {element} appears on {count} sequences of the deck"
                remedy = remedy or "give the element a unique id in the deck"
        super().__init__(
            "engine-invalid",
            record_id if record_id is not None else element,
            [str(deck)],
            remedy or "change the deck",
            record_kind=record_kind,
            detail=detail,
        )
        self.element = element
        self.count = count


@dataclass(frozen=True)
class Deck:
    """An Open XAL deck: its sequences, combo sequences and cavities.

    Attributes:
        path: The deck file, resolved.
        sequences: The top-level sequences by id, in deck order.
        combos: The combo sequences by id, in deck order.
        cavities: The cavities by id, in deck-s order within deck order.
    """

    path: Path
    sequences: Mapping[str, DeckSequence]
    combos: Mapping[str, ComboSequence]
    cavities: Mapping[str, Cavity]

    def paths(self) -> tuple[str, ...]:
        """Every path the deck offers: its sequences, then its combo sequences."""
        return (*self.sequences, *self.combos)

    def path_sequences(self, path: PathSetting) -> tuple[DeckSequence, ...]:
        """The sequences *path* names, refused unless they are known and contiguous."""
        name = _path_name(path)
        if isinstance(path, str):
            if path in self.combos:
                ids = self.combos[path].sequences
            elif path in self.sequences:
                ids = (path,)
            else:
                raise self._path_stop(name, f"path {name} is not in the deck")
        else:
            ids = tuple(path)
            if not ids:
                raise self._path_stop(name, "the path names no sequence")
        missing = [seq_id for seq_id in ids if seq_id not in self.sequences]
        if missing:
            raise self._path_stop(
                name, f"path {name} names sequence {', '.join(missing)}, which is not in the deck"
            )
        found = tuple(self.sequences[seq_id] for seq_id in ids)
        for previous, following in zip(found, found[1:], strict=False):
            if abs(following.s - previous.end) > CONTIGUITY_TOLERANCE_M:
                raise self._path_stop(
                    name,
                    f"path {name} is not contiguous: {previous.id} ends at s={previous.end:g} m"
                    f" but {following.id} starts at s={following.s:g} m",
                )
        return found

    def path_span(self, path: PathSetting) -> tuple[float, float]:
        """The deck s where *path* starts and where it ends."""
        found = self.path_sequences(path)
        return found[0].s, found[-1].end

    def resolve_path(self, path: PathSetting) -> tuple[Element, ...]:
        """The elements on *path*, in order; refuses a long element no engine models."""
        elements = tuple(
            element for sequence in self.path_sequences(path) for element in sequence.elements
        )
        for element in elements:
            if element.kind == OPAQUE and element.length > 0:
                raise ElementStop(
                    self.path,
                    element.id,
                    1,
                    record_id=_path_name(path),
                    record_kind="path",
                    detail=(
                        f"element {element.id} of type {element.deck_type} on path"
                        f" {_path_name(path)} has length {element.length:g} m and no engine"
                        " model"
                    ),
                    remedy="choose a path that does not cross the element",
                )
        return elements

    def cavities_on(self, path: PathSetting) -> tuple[Cavity, ...]:
        """The cavities on *path*, in path order."""
        ids = [sequence.id for sequence in self.path_sequences(path)]
        return tuple(
            cavity
            for seq_id in ids
            for cavity in self.cavities.values()
            if cavity.sequence == seq_id
        )

    def _path_stop(self, name: str, detail: str) -> FacilityBuildError:
        return FacilityBuildError(
            "engine-invalid",
            name,
            [str(self.path)],
            "name one of the deck's paths, or contiguous sequence ids",
            record_kind="path",
            detail=f"{detail}; the deck's paths are {', '.join(self.paths())}",
        )


def read_deck(path: DeckPath) -> Deck:
    """Read the Open XAL deck at *path*, once per file content on disk."""
    resolved = Path(path).resolve()
    try:
        stat = resolved.stat()
    except OSError as error:
        raise FacilityBuildError(
            "engine-invalid",
            resolved.name,
            [str(resolved)],
            "name a deck file that exists",
            record_kind="deck",
            detail=f"the deck cannot be read: {error.strerror or error}",
        ) from error
    return _read_cached(str(resolved), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=8)
def _read_cached(path: str, mtime_ns: int, size: int) -> Deck:
    del mtime_ns, size
    return _Reader(Path(path)).read()


def _path_name(path: PathSetting) -> str:
    return path if isinstance(path, str) else f"[{', '.join(path)}]"


class _Reader:
    """Builds one ``Deck`` from one file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.cavities: list[Cavity] = []

    def read(self) -> Deck:
        try:
            root = ET.parse(self.path).getroot()
        except ET.ParseError as error:
            raise FacilityBuildError(
                "engine-invalid",
                self.path.name,
                [str(self.path)],
                "write the deck as well-formed Open XAL XML",
                record_kind="deck",
                detail=f"the deck is not well-formed XML: {error}",
            ) from error
        sequences: dict[str, DeckSequence] = {}
        combos: dict[str, ComboSequence] = {}
        for child in root:
            if child.tag == "sequence":
                sequence = self._sequence(child)
                sequences[sequence.id] = sequence
            elif child.tag == "comboseq":
                combo_id = child.get("id", "")
                combos[combo_id] = ComboSequence(
                    combo_id,
                    tuple(ref.get("id", "") for ref in child if ref.tag == "sequence"),
                )
        return Deck(
            path=self.path,
            sequences=MappingProxyType(sequences),
            combos=MappingProxyType(combos),
            cavities=MappingProxyType({cavity.id: cavity for cavity in self.cavities}),
        )

    def _number(self, node: ET.Element, record_id: str, name: str, default: float) -> float:
        return self._value(node.get(name), record_id, f"{node.tag}@{name}", default)

    def _value(self, raw: str | None, record_id: str, name: str, default: float) -> float:
        """*raw* as a float; *default* when the deck leaves it out."""
        if raw is None or raw.strip() == "":
            return default
        try:
            return float(raw)
        except ValueError:
            raise FacilityBuildError(
                "engine-invalid",
                record_id,
                [str(self.path)],
                f"write {name} as a number",
                record_kind="element",
                detail=f"{name} is {raw!r}, not a number",
            ) from None

    def _sequence(self, node: ET.Element) -> DeckSequence:
        seq_id = node.get("id", "")
        start = self._number(node, seq_id, "pos", 0.0)
        length = self._number(node, seq_id, "len", 0.0)
        elements: list[Element] = []
        self._collect(node, seq_id, start, None, elements)
        elements.sort(key=lambda element: element.s)
        return DeckSequence(seq_id, start, length, tuple(elements))

    def _collect(
        self,
        node: ET.Element,
        top: str,
        start: float,
        cavity: str | None,
        out: list[Element],
    ) -> None:
        """Append every element under *node*, which starts at deck s *start*."""
        for child in node:
            if child.tag == "node":
                out.append(self._element(child, top, start, cavity))
            elif child.tag == "sequence":
                nested_start = start + self._number(child, child.get("id", ""), "pos", 0.0)
                attributes = _attributes(child)
                if "rfcavity" in attributes:
                    own: list[Element] = []
                    self._collect(child, top, nested_start, child.get("id", ""), own)
                    self.cavities.append(self._cavity(child, top, nested_start, attributes, own))
                    out.extend(own)
                else:
                    self._collect(child, top, nested_start, cavity, out)

    def _element(self, node: ET.Element, top: str, start: float, cavity: str | None) -> Element:
        element_id = node.get("id", "")
        deck_type = node.get("type", "")
        attributes = _attributes(node)
        kind = _NODE_KINDS.get(deck_type, OPAQUE)
        if deck_type == _ORIENTED_CORRECTOR:
            orientation = attributes.get("steerer", {}).get("orientation", "")
            kind = _ORIENTATIONS.get(orientation, OPAQUE)
        centre = start + self._number(node, element_id, "pos", 0.0)
        length = self._number(node, element_id, "len", 0.0)
        if kind in (HCORRECTOR, VCORRECTOR):
            length = 0.0
        aperture = None
        if "aperture" in attributes:
            block = attributes["aperture"]
            aperture = (
                self._value(block.get("x"), element_id, "aperture@x", 0.0),
                self._value(block.get("y"), element_id, "aperture@y", 0.0),
            )
        field = None
        if kind in (QUADRUPOLE, BEND, HCORRECTOR, VCORRECTOR):
            for tag in ("magnet", "steerer"):
                if tag in attributes:
                    raw = attributes[tag].get("dfltMagFld")
                    field = self._value(raw, element_id, f"{tag}@dfltMagFld", 0.0)
        frequency = None
        if kind == BPM and "bpm" in attributes:
            raw = attributes["bpm"].get("frequency")
            frequency = self._value(raw, element_id, "bpm@frequency", 0.0)
        return Element(
            id=element_id,
            kind=kind,
            deck_type=deck_type,
            s=centre,
            length=length,
            sequence=top,
            cavity=cavity if kind in (RF_GAP, FIELD_MAP) else None,
            aperture=aperture,
            field=field,
            frequency=frequency,
            parameters=attributes,
        )

    def _cavity(
        self,
        node: ET.Element,
        top: str,
        start: float,
        attributes: Mapping[str, Mapping[str, str]],
        elements: list[Element],
    ) -> Cavity:
        cavity_id = node.get("id", "")
        rf = attributes["rfcavity"]
        gaps: list[Gap] = []
        field_map_file = None
        for element in sorted(elements, key=lambda element: element.s):
            if element.kind == FIELD_MAP and field_map_file is None:
                field_map_file = element.parameters.get("fieldmap", {}).get("fieldMapFile", "")
            elif element.kind == RF_GAP:
                gap = element.parameters.get("rfgap", {})
                coeffs = gap.get("ttfCoeffs", "").split(",")
                gaps.append(
                    Gap(
                        id=element.id,
                        s=element.s,
                        length=self._value(gap.get("length"), element.id, "rfgap@length", 0.0),
                        amp_factor=self._value(
                            gap.get("ampFactor"), element.id, "rfgap@ampFactor", 1.0
                        ),
                        phase_factor=self._value(
                            gap.get("phaseFactor"), element.id, "rfgap@phaseFactor", 0.0
                        ),
                        ttf_coeffs=tuple(
                            self._value(value, element.id, "rfgap@ttfCoeffs", 0.0)
                            for value in coeffs
                            if value.strip()
                        ),
                    )
                )
        if field_map_file is not None:
            kind = FIELD_MAP
            gaps = []
        elif node.get("type") == "DTLTank":
            kind = DTL_TANK
        else:
            kind = RF_GAP
        return Cavity(
            id=cavity_id,
            kind=kind,
            sequence=top,
            s=start,
            length=self._number(node, cavity_id, "len", 0.0),
            frequency=self._value(rf.get("freq"), cavity_id, "rfcavity@freq", 0.0),
            amp=self._value(rf.get("amp"), cavity_id, "rfcavity@amp", 0.0),
            phase=self._value(rf.get("phase"), cavity_id, "rfcavity@phase", 0.0),
            amp_factor=self._value(rf.get("ampFactor"), cavity_id, "rfcavity@ampFactor", 1.0),
            gaps=tuple(gaps),
            field_map_file=field_map_file,
        )


def _attributes(node: ET.Element) -> Mapping[str, Mapping[str, str]]:
    block = node.find("attributes")
    if block is None:
        return _EMPTY
    return MappingProxyType({child.tag: MappingProxyType(dict(child.attrib)) for child in block})
