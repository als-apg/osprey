# Worked examples

Four small screens in `examples/`, each a complete document that passes `check`
with only the three expected kinds of finding (`spec_unavailable`,
`undocumented_type` on shapes, `write_not_relayed` on controls). They use real
channels of the accumulator ring (AR) and of insertion device 4.1. Copy the
pattern, not the channels: find your own with `search_pvs`.

To try one, create a draft with the same name and content, keep the file names
of the screens that refer to each other, and take a screenshot in both themes.

| File | Shows |
|---|---|
| `_supply-row.screen.json` | one supply as one row, the device in macros |
| `supply-page.screen.json` | a page: header, tile, column headings, the row placed six times, a bar plot |
| `sector-strip.screen.json` | a drawn strip of beam line: glyphs, colour rules, hover values, press to open |
| `gap-control.screen.json` | setpoint beside readback with a slider, and a drawing that moves with the readback |

## 1. A device as a template: `_supply-row.screen.json`

760 × 28, macros `DEV` (the supply's channel prefix) and `NAME` (what an
operator calls it), both with real defaults.

Left to right: the name, a `pv-led` on `${DEV}:On`, the setpoint as
`pv-text-input` on `${DEV}:Setpoint`, the readback as `pv-label` on
`${DEV}:Monitor`, a `pv-progress-bar` of the readback over the supply's range,
and a fault light: an `ellipse` whose `fillColor` rule is `Off` at 0, `MAJOR`
otherwise and `DISCONNECTED` until the channel answers.

Things to notice:

- The entry and the readback have the same width, precision and alignment, and
  stand side by side: the pair is read as one thing.
- No unit in the row. The page that places the rows names it once in the
  column heading.
- The entry asks before it writes, and the question names the device through
  the macro.
- The on light is a `pv-led` (two states, the channel's own), the fault light a
  shape with a rule (it needs a third, "no value", colour). Choose by how many
  states there are to tell apart.
- Range ±0.5 mrad: no slider. A slider moves in whole units.

## 2. The page: `supply-page.screen.json`

800 × 524. Bands from the top: header (title size 20, one muted line, a link
button at the right), a tile with six column headings in muted size 11 and six
`embedded-display` rows at a pitch of 30 px, then the orbit at the sector's six
monitors as a `pv-array-plot` in bar mode.

Things to notice:

- The headings sit at the same x as the columns of the row and carry the unit.
- The tile rectangle is the first child after the header, so everything else
  paints over it.
- The plot shows what the six supplies act on. A page of controls with the
  thing they control in view is a tool; without it, it is a form.
- Each row is three lines of JSON. A seventh supply is a seventh placement.

## 3. The drawing: `sector-strip.screen.json`

960 × 246. A beam `line` with an arrow, quadrupoles as upright rectangles,
the bending magnet as a lying one, monitors as circles, a corrector as a
triangle under the beam, names in a row beneath, the beam current as the one
large number at the top right.

Each magnet carries two rules and a hover:

```json
"rules": [
  {"id": "qf1-fill", "name": "QF 1: family colour while on", "targetProperty": "fillColor",
   "pvs": [{"name": "AR01:QF1:On", "trigger": true}],
   "conditions": [
     {"expression": "{0} != 0", "value": {"$role": "Family_Quad", "fallback": "#2f62c4", "fallbackDark": "#7b9cff"}},
     {"expression": "{0} == 0", "value": {"$role": "Off", "fallback": "#c6c7cc", "fallbackDark": "#3a3f45"}}],
   "default": {"$role": "DISCONNECTED", "fallback": "#6f6f6f", "fallbackDark": "#8d8d8d"}},
  {"id": "qf1-edge", "name": "QF 1: red outline on fault", "targetProperty": "lineColor",
   "pvs": [{"name": "AR01:QF1:Fault", "trigger": true}],
   "conditions": [{"expression": "{0} != 0", "value": {"$role": "MAJOR", "fallback": "#c4162a", "fallbackDark": "#e05454"}}],
   "default": {"$role": "Family_Quad", "fallback": "#2f62c4", "fallbackDark": "#7b9cff"}}
]
```

Things to notice:

- The fill says on or off, the outline says fault; the two never fight because
  they are two properties. The family stays visible in the outline while the
  supply is off, and in the fill while it is faulted.
- The hover has the name, what the element is, and the live setpoint and
  readback; the drawing itself has no numbers on it.
- Every element with a hover also has an `open_display`: without the action
  the hover would not show.
- The triangle sets `"hitArea": "shape"`, so its corners do not steal the press
  from a neighbour.
- Nothing on this page writes. An overview is safe to leave open.

To grow it: more elements at the same pitch; correctors of the other plane
above the beam; a row of gauges as `arc` half circles with a pressure band
rule; a strip of orbit bars under the names.

## 4. A control that can be felt: `gap-control.screen.json`

520 × 300. Left: the beam and the two jaws of the device, drawn as rectangles
whose `y` follows the gap readback through two formulas of the page. Right: the
request as an entry with a slider under it (15 to 101 mm, inside the channel's
limits), the readback beside the entry, and a bar of the readback over the same
range.

Things to notice:

- Entry and slider write the same channel. The entry is for an exact value,
  the slider for moving by feel; the slider's ends are captioned because it
  shows no number itself.
- The jaws follow the readback, not the request: the drawing shows the machine,
  the controls show the wish. While the device moves the two differ, and that
  is the information.
- The formulas only turn millimetres into pixels and `clip` their input. The
  number the operator reads comes straight from the channel.
- The slider's lower end is 15, not 14.1: it moves in whole units from `min`,
  and 14 would be under the limit.

## Sizes used in the examples

| Thing | Size |
|---|---|
| title | font 20, box 28 high |
| line under the title, headings, captions | font 11, box 14 to 18 high |
| names and values | font 13, box 20 to 24 high |
| row pitch | 30 |
| light | 14 × 14 |
| entry, value field | 100 to 110 × 22 to 26 |
| bar | 220 × 10 |
| button | 96 × 28 |
| tile | 16 px from the page edge, corner radius 4 |
