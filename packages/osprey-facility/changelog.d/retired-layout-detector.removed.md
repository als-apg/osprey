**Breaking change:** The module `osprey_facility.retired` (`find_retired`,
`refuse_retired`, `place_moves`, `render_script`),
`osprey_facility.errors.RetiredLayoutRefused` and
`osprey_facility.source_tree.retired_moves` and `retired_deck_prefix` are
removed, and no build refusal names a retired path or key any more:
`osprey upgrade` finds and changes them. A retired key is refused as any
unknown key is. A tree whose format stamp reads current is not searched for
old paths: a `scenarios/`, `decks/` or `measurement/` directory left at the
root of a facility tree, `simulation/seeds.yaml` and
`benchmarks/cross_paradigm/queries/` are not read and not reported. Run
`osprey upgrade` before calling `build_facility`, `run_stages` or
`load_sources` on a tree from an earlier release.
