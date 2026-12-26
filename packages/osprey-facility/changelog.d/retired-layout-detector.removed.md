**Breaking change:** The code that found, refused or rewrote a facility tree of
an earlier release is removed, and no build refusal names a retired path or key
any more: `osprey upgrade` finds and changes them. Removed are

- the module `osprey_facility.retired` with the names it held, among them
  `find_retired`, `refuse_retired`, `refuse_retired_wiring`, `place_moves`,
  `render_script` and `KeyRename`. `repository_root`, which it also held, is now
  in `osprey_facility.roots`;
- the modules `osprey_facility.wiring_rewrite` and
  `osprey_facility.scenario_rewrite`, with their `python -m` commands;
- `RetiredLayoutRefused`, `RetiredWiringRefused`, `refusal_ending`,
  `MOVE_HEADER` and `PASTE_HEADER` of `osprey_facility.errors`;
- `osprey_facility.source_tree.retired_moves` and `retired_deck_prefix`,
  `osprey_facility.sources.REFUSED_KEYS`, and
  `osprey_facility.wiring_records.is_retired` and `is_retired_fix`;
- `Joined`, `Joining`, `join_channels` and `names_quantity` of
  `osprey_facility.wiring_join`, which only the rewriters used.
  `records_by_quantity` gives the joined records.

A retired key is refused as any unknown key is. A tree whose format stamp reads
current is not searched for old paths: a `scenarios/`, `decks/` or
`measurement/` directory left at the root of a facility tree,
`simulation/seeds.yaml` and `benchmarks/cross_paradigm/queries/` are not read
and not reported. Run `osprey upgrade` before calling `build_facility`,
`run_stages` or `load_sources` on a tree from an earlier release.

Upgrade entry: none (Python API only)
