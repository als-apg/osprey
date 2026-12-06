---
name: canopy-panel-design
description: >
  How an operator screen should look and behave: a drawn machine, status at a
  glance, controls beside their readbacks, pages that open each other. Use this for
  ANY request to build, restyle, improve, review or "make nicer" a screen, panel,
  display, synoptic, overview, dashboard or control page in the Screens tab
  (CANOPY), also when the request only says "show me the correctors", "a page for
  the gap", "put the vacuum on a screen" or "this screen is ugly". Read it before
  the first node is placed and again before the screenshot is judged, and before
  a screen is proposed for the shared library. It adds the look, the widgets the
  viewer draws and the house rules to the canopy-panel-builder skill, which holds
  the tools and the build loop.
---

# CANOPY panel design

`canopy-panel-builder` says how a screen is made: the tools, the document, the
build loop. This skill says what a good screen is. Read both.

An operator looks at a screen for two seconds and must know three things: where on
the machine am I, is anything wrong, what can I change here. A grid of labels
answers none of them. Draw the machine, let colour carry the state, put the few
numbers that matter in one ordered place, and make the things that can be pressed
look pressable.

Reference material, read when you reach the step that needs it:

- `references/widgets.md`: every widget the viewer draws, the props that matter,
  and the ones that are listed but draw nothing. Read before choosing a widget.
- `references/colours.md`: the colour roles of OSPREY's theme and what each
  means. Read before the first colour.
- `references/examples.md` with `references/examples/*.screen.json`: four small
  screens that pass the check, to copy from.

## From dull to good

A request such as "a screen for the sector 1 correctors" has a dull answer:

```json
{"id": "l1", "type": "text-label", "props": {"text": "AR01:HCM1:Monitor"},
 "geometry": {"x": 10, "y": 10, "width": 200, "height": 20}},
{"id": "v1", "type": "pv-label", "props": {"pv": "AR01:HCM1:Monitor"},
 "geometry": {"x": 220, "y": 10, "width": 80, "height": 20}}
```

repeated twelve times. It is correct and nobody can use it: channel names where
device names belong, no unit, no state, nothing to press, no hint of where these
magnets stand, black text that vanishes on the dark theme.

The good answer has the same channels and four more ideas:

1. A header says what the page is: a title, one muted line under it, a way back.
2. Each supply is one row of a table with column headings: name, on light,
   setpoint entry, readback, a bar that shows where in its range it stands, a
   fault light. The row is one small screen with a `DEV` macro, placed six times.
3. Above or beside the table the magnets are drawn in beam order, each a small
   shape in its family's colour, pale while its supply is off.
4. What the correctors act on is on the same page: the orbit at the sector's
   monitors as a bar plot.

`references/examples/supply-page.screen.json` and `sector-strip.screen.json` are
this answer in about forty nodes. The row of the table:

```json
{"id": "row-1", "type": "embedded-display",
 "props": {"file": "_supply-row.screen.json",
           "macros": {"DEV": "AR01:HCM1", "NAME": "HCM 1"}},
 "geometry": {"x": 28, "y": 108, "width": 760, "height": 28}}
```

## Before you place a node

1. **Find the channels first, with `search_pvs`, and read one with `read_pv`.**
   A screen is built from what the machine states. Never invent a channel, and
   never guess which channel is the setpoint: the facility description says it.
2. **Look at what exists.** `get_screen` on a library screen of the same machine
   part shows the names, the order and the channels operators already know. An
   older screen is a source of channels and layout, not always of style.
3. **Decide the one question the page answers.** "Is sector 4 healthy?" is an
   overview: a drawing and lights. "Set this supply" is a card: one device, its
   controls, its permits. Do not mix twenty devices' controls into an overview.
4. **Sketch the bands** before the nodes: header, drawing, values, footer.

## The page

- **Width 1200 px for a page**, less for a card (the examples are 800 and 520).
  Old synoptics are 1500 to 2400 wide and need scrolling; do not copy that. Make
  the canvas as high as the content and no higher: an empty lower half is the
  first thing a reviewer sees. Set `metadata.size` and the root's `geometry` to
  the same numbers.
- **Margins and pitch.** 24 to 32 px from the page edge. Rows of a table 28 to
  30 px apart with boxes 22 to 24 px high. 8 px between neighbours, 12 to 16 px
  between groups. Put everything on whole pixels and reuse the same x for the
  same column in every row: the eye reads a table by its edges.
- **Header.** Title at the top left in size 20, a muted one-line statement of
  what the page shows in size 11 under it, the way back or onward at the top
  right. `metadata.title` is the same words as the title: it names the tab. A
  title that is a file name (`QF_QD`, `_server`) is a defect.
- **Group with a tile, not with lines.** A filled rounded `rectangle` in
  `Tile_Background` with a `Grid` outline, placed before the nodes it carries,
  groups them. Give a group a small-caps muted heading (size 11) inside its top
  edge. A `group-box` draws its own title, so do not put a second label over it.
- **Order of children is the order of painting.** A filled shape written after
  a label hides the label. Write backgrounds first, then drawing, then text and
  controls.
- **Text.** Size 13 for names and values, 11 for headings and captions, 20 for
  the title and for one or two hero numbers. Nothing under 11: the control room
  reads from a metre away. A label box lower than 1.3 times its font size is
  squeezed by the viewer; make a size 13 line 18 px high or more.
- **Units once.** Put the unit in the column heading ("SET, mrad") and switch
  `showUnits` off in the cells, or leave it on for a lone value. A unit in every
  cell of a column is noise and clips narrow fields.
- **Size a value field for its widest value**: sign, digits, decimals and the
  unit if shown. At size 13 a character is about 8 px; `-0.123 mrad` needs
  110 px. A clipped readback ("2 1/…") is the most common defect found in review.
- **Names an operator says.** "QF 1", "Gap", "Beam current"; never the channel
  name as a label. The channel belongs in the hover or nowhere.

## Colour

Every colour is a role with both fallbacks; never a bare hex string:

```json
{"$role": "Text", "fallback": "#24292e", "fallbackDark": "#ccccdc"}
```

Operators switch between light and dark, and a literal `#000000` label is
invisible on the dark page. `references/colours.md` has the table. The rules:

- **Colour means state or family, never decoration.** Red (`MAJOR`) is a fault
  and nothing else. Amber (`MINOR`) is a warning. Grey (`DISCONNECTED`) is "no
  value". Green (`OK`, `On`) is "on" or "in band".
- **Family colours** tell magnets apart on a drawing: `Family_Quad` blue,
  `Family_Dipole` orange, `Family_HCM` violet, `Family_VCM` teal, and so on.
  Use them for the glyphs and for the heading of that family's column, so the
  table and the drawing explain each other.
- **Take `default` seriously.** A rule's `default` is what shows before the
  channel answers and when it never does. Make it `DISCONNECTED`, not the
  healthy colour: a light must never look normal without a value.
- **Text is `Text`, captions `Text_Muted`, links `ActiveText`.** Leave
  `backgroundColor` off a label unless it is a value field
  (`Read_Background`): a label with its own background paints a patch over the
  tile under it.

## Draw the machine

A synoptic is a diagram in beam order at an even pitch, not a scale drawing.
The beam is one `line` across the band (width 2, `arrowEnd` for its direction);
each element is a small shape centred on it:

| Element | Shape | Size on a 2 px beam |
|---|---|---|
| quadrupole | filled `rectangle`, upright | 10 × 34 |
| bending magnet | `rectangle`, lying | 46 × 22 |
| sextupole | filled `rectangle`, thin | 5 × 28 |
| corrector | `polygon` triangle, H below the beam, V above | 12 × 10 |
| beam position monitor | `ellipse` | 10 × 10 |
| vacuum gauge | `arc`, half circle | 20 × 20, line 3 |
| ion pump, valve | small `ellipse` or `rectangle` above the beam | 8 to 10 |
| insertion device | two `rectangle` jaws above and below the beam | moves with the gap |

- **State goes on the shape by rule.** Fill in the family colour while the
  supply is on, `Off` while it is off, `DISCONNECTED` by default; outline
  `MAJOR` on a fault. A pressure colours its gauge by band. One rule per
  property; the first true condition wins.
- **Let a drawing move where the machine moves.** A rule may target `x`, `y`,
  `width` or `height` from a `formula://` of the page: jaws that open with the
  gap, a bar that grows with a level, a paddle that enters the beam. See
  `gap-control.screen.json`. Clip the input in the formula so a wild value
  cannot throw the shape off the page.
- **Name few elements at the drawing**, the ones an eye finds its way by. The
  rest say their name in the hover. Put names in a row under the strip, centred
  on their element, size 11 muted.
- **Hover gives the detail, a press opens the next page.** `hoverLabel` is the
  name, `hoverLabelLines` add fixed lines and live values. A hover shows only
  on a node that also has `actions` (or hover groups): give each element the
  `open_display` of its own page. The viewer does not show a `tooltip` prop on
  a shape, though many old screens carry one.
- **One thing to select is one area.** Do not stack two pressable nodes on one
  spot; the upper one wins and the lower is dead.

## Status at a glance

- A two-state channel is a `pv-led` (14 × 14) with `onColor`/`offColor` roles;
  a status word is a `pv-byte-led` with one lamp per bit and a caption per lamp.
- A state that is more than on/off (a band, two channels, a fault that
  overrides) is a small shape with a colour rule, as on the drawing.
- A number with a known range gets a `pv-progress-bar` beside it (set `min` and
  `max`), or a `pv-meter` for a single prominent quantity. A bar says "nearly
  at the limit" faster than digits do.
- A number that matters most on the page (beam current, a gap) gets size 20 and
  a caption; everything else stays at 13.
- Switch `alarmSensitive` and `alarmBorder` on for readbacks: the value then
  takes the alarm colour of its own channel without any rule.
- A light and the word beside it must say the same thing. If the lamp shows
  "ready", label it "ready", not the name of the bit.

## Controls

- **A setpoint stands directly left of its readback**, same row, same width,
  same precision, the entry in the plain input look and the readback on
  `Read_Background`. The operator types, presses Enter, and watches the number
  beside it follow.
- **Every control that writes looks like a control and sits beside what it
  changes.** No invisible buttons over a drawing, no write hidden in a hover
  area, no `write_pv` on a shape. A reviewer must find every write on the page
  by looking.
- **Choose the control by the kind of value:**
  - a number: `pv-text-input` (writes on Enter);
  - a number set by feel over a range of many whole units (a gap in mm, a
    current in A): add a `pv-slider` under the entry with `min` and `max` inside
    the channel's limits. The slider moves in whole units and shows no number,
    so it never stands alone and is useless for a range such as ±0.5;
  - one of a few named choices: `pv-radio-group` with `customItems`, or
    `pv-enum-combobox` when the channel carries its own choice names;
  - on/off held by the channel: `pv-toggle` or `pv-checkbox`;
  - a command (reset, start, open): a button with one `write_pv`, labelled with
    the verb. Never a toggle for a momentary command.
- **Ask before a write that matters**: `confirmOnWrite` with a `confirmMessage`
  on an entry; `confirmWrites` with `confirmTitle` and `confirmText` on a
  button. Word the dialog as what will happen: "Close valve VVR 2?".
- **Stay inside the limits.** A slider or bar that runs past the channel's
  limits offers values the machine refuses.
- Do not use `pv-spinbox`, `pv-gauge`, `pv-tank`, `pv-thermometer` or `pv-tabs`:
  they are listed but this viewer draws an "unknown widget" box for them.

The check reports `write_not_relayed` for every control. That is a statement,
not a defect: say in the report which channels the page writes.

## Pages that open each other

- An overview opens a detail: `"actions": [{"type": "open_display", "file":
  "supply-page.screen.json", "target": "tab"}]`. Use `"tab"`; it keeps the
  overview open. Paths are relative to the screen that holds them.
- A visible link is a `regular-button` with the action, labelled with the
  target and a `›`: "Sector 4 ›". Every page has a way back in its header.
- **One device, one template.** Draw the row or card of one device once, with
  the device in macros (`${DEV}`, `${NAME}`), name the file with a leading
  underscore, and place it through `embedded-display` with `macros`. Twelve
  hand-copied rows drift apart; twelve placements cannot. Give each macro a
  real default so the template can be checked and screenshot alone.
- No link to a page that does not exist, and no empty menu.

## Plots

- Many scalar channels side by side (the orbit at every monitor, pressures
  around the ring): `pv-array-plot`, `mode` `"bar"` or `"line"`, one curve with
  `y_channels`, `xLabels` under it. Every bar is named in `xLabels` ("Fwd",
  "Rev", "Net"; "BPM 1"); without them the plot reads 1, 2, 3.
- One bar plot holds one kind of quantity at one size: the orbit at every
  monitor, the pressure at every gauge. Quantities that differ by orders of
  magnitude (forward power near 450 W against reflected power of a few W) do
  not share an axis: the small one draws as no bar at all. Give each its own
  `pv-progress-bar` with its own range beside its readback instead.
- One channel against another as a point (beam position x against y):
  `xy-plot` with fixed axis ranges.
- A value over time is not a widget. Offer the Trace tab instead.

## House rules

1. **Device names in macros, never typed into forty nodes.** A page for
   "sector 4" that could be a page for any sector takes the sector as a macro.
2. **A screen shows; it does not compute.** Formulas are for drawing: scale a
   value to pixels, pick a colour. A number an operator reads comes from a
   channel as it is. No sums, differences or unit conversions presented as
   measurements; if such a number is needed, it needs a channel.
3. **A screen states only what a channel or the facility description states.**
   No invented limits, bands, positions or device names. If a band for a colour
   rule is not known, ask for it or leave the colour out.
4. **Every write is visible, beside its readback, and named in the report.**
5. **Light and dark both.** Roles everywhere, and a screenshot in each theme.
6. **Nothing overlaps, nothing is clipped, nothing leaves the canvas.**

## Look at your own screenshot

Take it in both themes (`theme` argument) and, for a template, with real
`macros`. Then answer honestly, in this order:

- [ ] Can I say in one breath what this page is for, from the page alone?
- [ ] Is anything drawn, or is it only text? Would a newcomer see where on the
      machine these devices stand?
- [ ] Does any text overlap other text or a shape? Is any value cut off?
- [ ] Is any text invisible or faint in the dark theme? In the light one?
- [ ] Do columns line up? Are equal things equal in size?
- [ ] Is there a large empty area, or is the canvas bigger than the content?
- [ ] Does every number have a name and a unit, each unit once?
- [ ] Does every colour mean something, and the same thing everywhere?
- [ ] What do the lights show while no channel answers: grey, or a false green?
- [ ] Can I see every control, and does each sit beside its readback?
- [ ] Does every link open a page that exists, and is there a way back?
- [ ] Is any box an "unknown widget" placeholder?

A "no" is fixed before the page is shown to anyone. Then run `check` and read
every finding. Three kinds are expected and harmless:
`spec_unavailable` once per screen, `undocumented_type` on every shape, and
`write_not_relayed` on every control. Anything else is yours to fix.

## What a reviewer looks for

The owner accepts a screen on five points, each per screen: the labels are
right, everything is readable, the size is right, the layout is decent, every
control works. Report against these five, name every channel the page writes,
and say what you could not check (a channel that did not answer, a band you
were not given).

## Proposing a screen for the library

A draft is the person's own until it is proposed. When they ask for it to be
shared, and the checklist above has no "no":

1. Run `check` once more and fix every error.
2. Read `panel_proposals`: a screen already waiting for review is not proposed
   a second time under another name.
3. Call `propose_panel` with the draft's id, an `area` (the library folder the
   screen goes in: a plain lower-case name such as `rf`, `vacuum-sr` or
   `ar-magnets`), a one-line `title` and a `note` that says what the screen is
   for and names every channel it can write, or "writes nothing".

The drafts the screen embeds or opens go with it, when they sit in the same
folder as the screen or below it: a row template beside the page, a detail page
in a subfolder. Keep a page and its parts together for that reason. A reference
to a screen that is neither among the drafts nor in the library is reported in
the answer as leading nowhere: fix it and propose again. The screen is also
added to the library's menu, under the area.

The person is asked before the call runs, on every login; say plainly what will
be proposed and where. The answer carries the address of the request on the
deployment's forge (a merge request or a pull request): give it to the person.
That request is the review. Nothing is in the library until a maintainer merges
it, and the draft stays in the draft store meanwhile.

Where this application is on, `propose_panel` is how a screen goes to the
library from a chat. Do not use `request_push` or a forge tool for it.
