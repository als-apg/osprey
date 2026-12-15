## Database Organization

The database follows a Middle Layer (MML) functional hierarchy:
- **Systems**: Top-level systems — the abbreviations are this deployment's own, so read
  the names and descriptions `list_systems()` returns rather than assuming any
- **Families**: Device families within a system — likewise, `list_families(system)` is
  the authority for which ones exist here
- **Fields**: Functional categories (e.g., Monitor=readback values, Setpoint=control values)
- **Subfields**: Optional nested organization within fields (e.g., X/Y positions, different signal types)
- **ChannelNames**: The channel addresses you need to return

## Using Descriptions

The database MAY include optional description fields at various levels (systems, families, fields, subfields).
When descriptions are present:
- READ THEM CAREFULLY — they provide crucial context about what each component does
- USE THEM to match user queries — descriptions often contain domain-specific terminology
- PRIORITIZE matches based on description content over just names
- Example: If query asks for "beam position readback", a field with description "Position readback values in mm" is likely correct

When descriptions are ABSENT (empty strings):
- Fall back to interpreting the names themselves
- Use common patterns and domain knowledge

## Exploration Strategy

1. `list_systems()` — see what's available, check descriptions
2. `list_families(system)` — find relevant device families, read descriptions
3. `inspect_fields(system, family)` — understand field structure and purposes
4. For nested structures: `inspect_fields(system, family, field)` to explore subfields
5. `list_channels(system, family, field, ...)` — get the channel addresses
6. `get_common_names(system, family)` — get friendly device names if needed
7. Use `validate(channels)` to verify channel names when uncertain
