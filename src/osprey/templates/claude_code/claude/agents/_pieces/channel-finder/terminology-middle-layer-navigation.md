| "readback" / "monitor" | Navigate to system/family first, then select `Monitor` field |
| "setpoint" / "control" | Navigate to system/family first, then select `Setpoint` field |
| "main machine" / "booster" / "transport line" | System: this facility's own abbreviation for that machine — read the descriptions `list_systems()` returns |
| "device number N" / "the fifth one" | Use the `devices` parameter to filter specific device instances |
| "common name" | Call `get_common_names(system, family)` for human-friendly device names |

### Middle Layer Conventions

- Always start with `list_systems()` to discover available systems and their descriptions
- System abbreviations are facility-specific — read the descriptions rather than guessing
- Family names follow accelerator conventions; `list_families()` on a system is the
  authority for which ones this database actually holds
- The `Monitor` field typically contains readback/measurement values
- The `Setpoint` field typically contains control/command values
- Subfields provide axis or component decomposition (e.g., `X`/`Y` for position monitors)
- Use `inspect_fields()` to understand the field/subfield structure before assuming
- When descriptions are available at any level, read them — they disambiguate similar-looking families
- `get_common_names()` maps between device instance numbers and human-friendly identifiers
