# Widgets the viewer draws

`list_widgets` names every type and `get_widget` the props it consumes. This
deployment stages no prop schemas, so `get_schema` answers `spec_unavailable` and
`get_widget` gives names without types or meaning. This page fills that gap for
the props that matter on an operator screen. Every type and prop below is one the
viewer reads. If a prop is not here and not in `get_widget`,
do not write it.

Geometry is always canvas coordinates, also for a node inside a container. The
points of a `line` or `polygon` are the exception: they are relative to the
node's own box. Inside an embedded screen the coordinates start again at 0, 0.

## Contents

1. Listed but not drawn
2. Text and values
3. Controls
4. Status
5. Shapes
6. Any node: press, hover, outline, visibility
7. Rules and formulas
8. Containers and reuse
9. Plots

## 1. Listed but not drawn

`list_widgets` names these, and the viewer draws an "unknown widget" placeholder
for them. Use the replacement.

| Do not use | Use instead |
|---|---|
| `pv-spinbox` | `pv-text-input`, with a `pv-slider` if the range is whole units |
| `pv-gauge` | `pv-meter` |
| `pv-tank`, `pv-thermometer` | `pv-progress-bar` with `orientation: "vertical"` |
| `pv-tabs` | separate pages joined by `open_display` |
| `shell-command-button` | nothing; it is inert |

`frame`, `qwidget-container`, `scroll-area` and `tabs` draw their children and no
chrome of their own. For a visible group use a filled `rectangle` as a tile.

## 2. Text and values

**`text-label`**: `text`, `fontSize`, `align` (`left`, `center`, `right`),
`foregroundColor`, `backgroundColor`, `borderColor`, `fontFamily`. Leave
`backgroundColor` off unless the label is a field.

**`pv-label`** (a readback): `pv`, `precision`, `showUnits`, `align`, `fontSize`,
`foregroundColor`, `backgroundColor`, `alarmSensitive` (the text takes the
channel's alarm colour), `alarmBorder` (so does the border), `format`,
`precisionFromPV`.

- Always set `precision`. Without it a readback shows every digit the channel
  sends and flickers.
- `align: "right"` for numbers in a column, so the decimal points line up.
- A value field uses `Read_Background`; height 22 to 24 at size 13.

## 3. Controls

Every control draws the `write_not_relayed` finding in `check`. That is expected.

**`pv-text-input`**: `pv`, `precision`, `align`, `fontSize`, `confirmOnWrite`,
`confirmMessage`, colours. Writes on Enter, never on leaving the field. Known
limit: the number shown while not editing ignores `precision`, so the readback
beside it is where the operator reads the value.

**`pv-slider`**: `pv`, `min`, `max`. Always set `min` and `max`; without them the
slider takes the channel's limits or 0 to 100. It writes when the handle is
released, moves in steps of one whole unit, lies horizontally and shows no
number. So: only for ranges of many whole units, always with a `pv-text-input`
and a readback beside it, and with captions for both ends. `orientation`,
`showValue`, `increment` and `showScale` are accepted and change nothing.

**`pv-radio-group`**: `pv`, `customItems` (the captions, in the order of the
channel's values from 0), `orientation` (`horizontal`, `vertical`), `fontSize`.
Without `customItems` it takes the channel's own choice names. Give it room:
about 60 px per item horizontally.

**`pv-enum-combobox`**: `pv`. A drop-down of the channel's own choices; for more
than three or four.

**`pv-toggle`**: `pv`, `onLabel`, `offLabel`. **`pv-checkbox`**: `pv`, `label`.
For a state the channel holds. Not for a command.

**`pv-button`**: `pv` (the channel written), `label`, `pressValue`,
`releaseValue`, `readbackPV`, `onLabel`, `offLabel`, `buttonType`. For a command
or a button that shows its channel's state.

**`regular-button`**: `label`, `actions`. The button for navigation and for a
command written as a `write_pv` action:

```json
{"id": "reset", "type": "regular-button",
 "props": {"label": "Reset",
           "confirmWrites": true, "confirmTitle": "Reset supply HCM 1?",
           "confirmText": "Clears the latched fault of AR01:HCM1.",
           "actions": [{"type": "write_pv", "pvName": "AR01:HCM1:Reset", "value": 1}]},
 "geometry": {"x": 640, "y": 100, "width": 96, "height": 28}}
```

`confirmVerb` words the dialog's button; `actionsAsMenu: true` turns several
actions into a menu to pick from.

Sizes: a button 28 high and at least 96 wide; an entry 24 to 26 high.

## 4. Status

**`pv-led`**: `pv`, `onColor`, `offColor`, `bit` (which bit of a word). 14 × 14.
Give both colours as roles (`On`, `Off`).

**`pv-byte-led`**: `pv`, `numBits`, `shift` (first bit), `bigEndian`, `onColor`,
`offColor`. One lamp per bit; put a caption beside or under each lamp.

**`pv-progress-bar`**: `pv`, `min`, `max`, `orientation` (`horizontal`,
`vertical`). 8 to 12 px thick. Always set `min` and `max` (default 0 to 100).

**`pv-meter`**: `pv`, `min`, `max`, `label`, `showValue`. A dial; about 64 × 56
at the least. For one prominent quantity, not for a column of twenty.

## 5. Shapes

All colours are roles. `lineWidth` in px; `lineStyle` is `solid`, `dashed` or
`dotted`.

| Type | Props |
|---|---|
| `rectangle` | `lineColor`, `lineWidth`, `lineStyle`, `fill`, `fillColor`, `cornerRadius` |
| `ellipse` | `lineColor`, `lineWidth`, `fill`, `fillColor` |
| `arc` | `lineColor`, `lineWidth`, `startAngle`, `spanAngle` (degrees) |
| `line` | `lineColor`, `lineWidth`, `lineStyle`, `points`, `arrowStart`, `arrowEnd`, `arrowSize` |
| `polygon` | `lineColor`, `lineWidth`, `lineStyle`, `points`, `closed`, `fill`, `fillColor`, `hitArea`, `hitWidth`, `hoverLabelAt` |

- `points` is a list of `{"x", "y"}` inside the node's box. Make the box as big
  as the points need plus the line width, or the stroke is cut at the edge.
- A dashed outline with no fill reads as "placed by order, not surveyed" or
  "state unknown". Use it for that and nothing else.
- `polygon` with `"hitArea": "shape"` is pressed and hovered on its outline, not
  on its whole box: needed where glyphs stand close.
- `check` reports `undocumented_type` for every shape here. Expected.
- `image-view` (`src`, `stretchMode`) shows a picture stored beside the screen.
  A drawn shape takes a role and follows the theme; a picture does not.

## 6. Any node: press, hover, outline, visibility

| Prop | Meaning |
|---|---|
| `actions` | what a press does: `open_display` (`file`, `target`: `tab`, `replace`, `window`; optional `macros`), `write_pv` (`pvName`, `value`), `open_webpage` (`url`: http(s) or root-relative) |
| `hoverLabel` | the name shown on hover; keep it under 40 characters |
| `hoverLabelLines` | lines under it: `{"text": "…"}` or `{"label": "set", "pv": "…", "precision": 3, "showUnits": true}` |
| `outlineColor`, `outlineWidth` | an outline just inside the node's box; both are rule targets |
| `visible` | `false` hides the node; a rule on `visible` shows it by state |
| `rotation` | degrees |
| `opacity` | transparency, 0 to 100 |

A hover label appears only on a node that has `actions` (or belongs to a hover
group). A node with `hoverLabel` alone says nothing. The `tooltip` prop that old
screens carry is not shown on shapes.

`hoverGroups` (a list of group names, narrowest first) and `hoverDimGroup` light
up every node of a group together and dim the rest: for a supply that feeds
several magnets, or a sector of a ring.

Put `write_pv` only on a button. A shape that writes is a hidden control.

## 7. Rules and formulas

A rule sets one property of its node from live values:

```json
"rules": [{
  "id": "qf1-fill", "name": "QF 1: family colour while on",
  "targetProperty": "fillColor",
  "pvs": [{"name": "AR01:QF1:On", "trigger": true}],
  "conditions": [
    {"expression": "{0} != 0", "value": {"$role": "Family_Quad", "fallback": "#2f62c4", "fallbackDark": "#7b9cff"}},
    {"expression": "{0} == 0", "value": {"$role": "Off", "fallback": "#c6c7cc", "fallbackDark": "#3a3f45"}}
  ],
  "default": {"$role": "DISCONNECTED", "fallback": "#6f6f6f", "fallbackDark": "#8d8d8d"}
}]
```

- `{0}`, `{1}` are the channels of `pvs` in order. The first true condition
  wins; `default` shows when none is true or a channel has no value.
- Targets: any prop of the node (`fillColor`, `lineColor`, `outlineColor`,
  `text`, `visible`, …) and the geometry `x`, `y`, `width`, `height`.
- One rule per property. Two rules on `fillColor` fight.
- Bands: order the conditions from the best state outward
  (`{0} < 2e-09` OK, `{0} < 1e-08` MINOR, else MAJOR).

A formula of the page gives a rule a computed number, for drawing only:

```json
"formulas": [{"name": "jaw_top_y", "kind": "scalar",
              "expression": "166 - (2 + 0.4 * clip({g}, 0, 100))",
              "bindings": {"g": "SR04U___GDS1PS_AM00"}}]
```

```json
"rules": [{"id": "jaw-top-y", "name": "upper jaw follows the gap",
           "targetProperty": "y", "formula": "formula://jaw_top_y", "default": 150}]
```

Always `clip` the input and give the rule a `default` that is a sane resting
place. A `formula://` channel is read-only.

## 8. Containers and reuse

**`embedded-display`**: `file` (relative to this screen), `macros` (an object:
name to value). The embedded screen sees the parent's macros plus these. Make
the node's `geometry` the size of the embedded screen's `metadata.size`.

A screen declares its macros as a list with defaults:

```json
"macros": [{"name": "DEV", "default": "AR01:HCM1"}, {"name": "NAME", "default": "HCM 1"}]
```

Write `${NAME}` in any string prop. Use real defaults so the template can be
checked and looked at alone.

**`group-box`**: `title`, `foregroundColor`. Draws a frame and its title. Its
children keep canvas coordinates.

**A link that passes a device on.** `open_display` takes `macros` beside `file`
and `target`, so one detail page serves every device:

```json
"actions": [{"type": "open_display", "file": "supply-card.screen.json",
             "target": "tab", "macros": {"DEV": "AR01:HCM1", "NAME": "HCM 1"}}]
```

Prefer a `regular-button` with this action over `related-display-button`
(`label`, `file`, `macros`), which no screen of the library uses.

## 9. Plots

**`pv-array-plot`**: many scalar channels as one curve, a sample each.

```json
{"id": "orbit", "type": "pv-array-plot",
 "props": {"title": "Horizontal orbit, sector 1 (mm)", "mode": "bar",
           "curves": [{"name": "x",
                       "color": {"$role": "ActiveText", "fallback": "#1f62c4", "fallbackDark": "#6e9fff"},
                       "y_channels": ["AR01C:BPM1:SA:X", "AR01C:BPM2:SA:X", "AR01C:BPM3:SA:X"]}],
           "yAxes": [{"name": "mm", "label": "mm"}],
           "xLabels": ["BPM 1", "BPM 2", "BPM 3"]},
 "geometry": {"x": 16, "y": 308, "width": 768, "height": 200}}
```

`mode` is `bar` or `line`. `scale` multiplies every value (1000 turns mm into
µm; say so in the title). At least 160 px high. `xLabels` is not optional:
one name per channel, in the order of `y_channels`; without it the axis counts
1, 2, 3. All channels share one y axis, so put only values of one kind and size
on one plot.

**`xy-plot`**: one channel against another.

```json
{"id": "spot", "type": "xy-plot",
 "props": {"showLegend": false,
           "curves": [{"name": "beam", "x_channel": "AR01C:BPM1:SA:X", "y_channel": "AR01C:BPM1:SA:Y",
                       "color": {"$role": "MAJOR", "fallback": "#c4162a", "fallbackDark": "#e05454"},
                       "symbol": "circle", "symbolSize": 7, "traceType": "none", "yAxisName": "y0"}],
           "xAxis": {"name": "x", "label": "x, mm", "minRange": -5, "maxRange": 5, "autoRange": false, "grid": true, "visible": true},
           "yAxes": [{"name": "y0", "label": "y, mm", "minRange": -5, "maxRange": 5, "autoRange": false, "grid": true, "visible": true}]},
 "geometry": {"x": 600, "y": 100, "width": 180, "height": 180}}
```

Fix the axis ranges: a point on an auto-ranged plot never seems to move.

**`waveform-plot`** draws one array channel per curve (`y_channel`). A page that
is little more than a waveform plot belongs in the Waveform tab instead.
