# Colours

A colour on a screen is a role: a name the deployment's colour scheme gives a
light and a dark value. Write every colour as

```json
{"$role": "Text", "fallback": "#24292e", "fallbackDark": "#ccccdc"}
```

The scheme's value is used where the scheme has the role; the fallbacks are used
where it has not. Give both fallbacks always, with the values of the tables
below, so a screen looks the same wherever it is opened. A bare `"#rrggbb"`
string has one value for both themes and is the cause of every "invisible in
dark" defect found so far.

The roles below are the ones OSPREY's theme defines; a deployment's own theme
may add to them. A role name that is not in the scheme draws an `unknown_role`
warning in `check` and paints its fallback. Use the names below first.

## Page and text

| Role | Light | Dark | Use |
|---|---|---|---|
| `Display_Background` | `#fafbfc` | `#181b1f` | the page (the root's `backgroundColor`) |
| `Tile_Background` | `#ffffff` | `#22252b` | the filled rectangle behind a group |
| `Grid` | `#d8d9da` | `#2c3235` | outline of a tile, rules between rows |
| `Grid_Fill` | `#ecedef` | `#22252b` | a quiet band, a table's heading row |
| `Text` | `#24292e` | `#ccccdc` | names, values, titles |
| `Text_Muted` | `#6e6e77` | `#8e8e9a` | headings, captions, the line under a title |
| `ActiveText` | `#1f62c4` | `#6e9fff` | links, the beam on a drawing, a selected thing |
| `Read_Background` | `#ecedef` | `#141619` | a readback's field |
| `Write_Background` | `#ffffff` | `#141619` | an entry's field |
| `Button_Background` | `#ecedef` | `#2c3235` | a button |
| `Selected_Tint` | `#dbe7fb` | `#22385e` | behind the selected row or choice |

## State

| Role | Light | Dark | Means |
|---|---|---|---|
| `OK`, `On` | `#56a64b` | `#73bf69` | on, open, in band |
| `Off` | `#c6c7cc` | `#3a3f45` | off, closed, out of the beam; a known quiet state |
| `MINOR`, `Attention` | `#b5710d` | `#f5b73d` | warning; readback off its setpoint |
| `MAJOR`, `STOP` | `#c4162a` | `#e05454` | fault, tripped, out of limits |
| `INVALID` | `#a56eff` | `#be95ff` | the value cannot be trusted |
| `DISCONNECTED` | `#6f6f6f` | `#8d8d8d` | no value: the default of every state rule |
| `On_Tint` | `#dcefd9` | `#1f3a24` | a soft green behind an "on" choice |
| `Attention_Tint` | `#fbe7c6` | `#4a3a14` | a soft amber behind a row that needs a look |
| `Transparent` | `#ffffff00` | `#16161600` | no fill; a pressable area over a drawing |

Rules for state colours:

- Red is a fault and nothing else. Do not use `MAJOR` for a title, a family, a
  plot curve or a "stop" that is not a stop.
- `Off` and `DISCONNECTED` are different greys on purpose: one is a known state,
  the other is no knowledge. Never show `Off` or `OK` before a value has arrived.
- State never rests on colour alone where it matters: a fault also has a word
  or a mark beside it, for the colour-blind and for a printed page.
- Green everywhere is as loud as red everywhere. On a page of forty supplies
  that are all on, consider leaving "on" quiet (the family colour or `Off`/grey)
  and letting only what is wrong carry a strong colour.

## Families

For glyphs on a drawing and for the heading of that family's column or block.

| Role | Light | Dark | Family |
|---|---|---|---|
| `Family_Quad` | `#2f62c4` | `#7b9cff` | quadrupoles |
| `Family_Dipole` | `#d9822b` | `#f0a252` | bending magnets |
| `Family_HCM` | `#6f4fc2` | `#9d82e6` | horizontal correctors |
| `Family_VCM` | `#1a9fb0` | `#4cc3d4` | vertical correctors |
| `Family_Solenoid` | `#a0702a` | `#c9975a` | solenoids |
| `Family_BC` | `#5b6f8a` | `#8fa3bf` | bucking coils |
| `Family_Septum` | `#8b8f99` | `#a7abb5` | septa |
| `Family_RF` | `#b8478f` | `#d97ab5` | RF cavities and structures |
| `Family_Gun` | `#3d8b5f` | `#6cc192` | the gun |
| `Family_Other` | `#6e6e77` | `#8e8e9a` | monitors, pumps, everything without a family |

The scheme has no role for sextupoles. The older sector screens draw them in
violet under the name `Sextupole` (`#7c4dff` / `#b59cff`), which is close to
`Family_HCM`; if both are on one drawing, tell them apart by shape (a thin
upright bar against a triangle) and say in the report that the role is missing.

Family colours are never state colours: none of them is the red of `MAJOR` or the
green of `OK`, so a red outline on an orange dipole still reads as a fault.

## Names you will meet in existing screens

Older and generated screens use names of their own, each with fallbacks, for the
same things: `Page_Text`, `Page_Background`, `Field_Background`, `Box_Border`,
`Led_On`, `Led_Off`, `Quadrupole`, `Dipole`, `Beam`, `Normal_Fill`, `Focus`,
`Control_Action`, `Material_Steel` and others. They paint their fallbacks. When
you restyle such a screen, keep its names consistent within the screen; when you
build a new one, use the scheme's roles above.

## Contrast check

Before the screenshot is accepted, look at it in both themes for:

- muted text on a tile: still readable at size 11?
- a family glyph in its `Off` colour against the tile: still visible?
- an amber or red outline 2 px wide around a small glyph: visible at arm's
  length? If not, make the outline 2 px and the glyph a little larger rather
  than filling the whole glyph red, which hides its family.
