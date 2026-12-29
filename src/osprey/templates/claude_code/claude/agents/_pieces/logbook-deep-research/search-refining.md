- **Use `exclude_entry_ids`** on subsequent searches to avoid seeing the same entries
- **Reformulate queries** based on vocabulary and terminology found in results
- **Expansion is on by default** when a facility vocabulary is configured
  (`capabilities` reports `vocabulary.expand_by_default`) — `keyword_search` expands
  shorthand and acronyms, and `semantic_search` and `hybrid_search` do too once the
  facility also expands its entries; pass `expand_query: true`/`false` to force or
  suppress it where it applies, and check `expanded_terms` for what was applied.
  `expanded_terms` lists only what was added to your query; `semantic_search` and
  `hybrid_search` can also match an entry through vocabulary terms added to the
  entry text, and `expand_query: false` does not switch that off.
  `keyword_search` also accepts `*` globs (3+ literal characters, e.g. `BPM*`) and
  `/regex/` tokens for control-system names
- **Keyword words are all required**: only when no entry has every plain word
  does `keyword_search` return entries holding most of them, ranked, with
  `matched_terms`/`missing_terms` and a `partial` diagnostic. Put dates and
  authors in `start_date`/`end_date`/`author`, never in the query text (a bare
  `end_date` includes that day); join alternatives with `OR` to widen
- **Use `browse`** with date filters for chronological exploration
- **Use `filter_options`** to discover authors and source systems for filtering
