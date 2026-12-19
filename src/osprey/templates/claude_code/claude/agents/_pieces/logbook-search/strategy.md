## Multi-Strategy Search Pattern

Follow this approach to find the most relevant logbook entries:

1. **Check capabilities** (first call only): `capabilities` — confirm which
   search modes are available.

2. **Keyword search first**: `keyword_search(query=...)` — start with exact term
   matching. This is fast and precise for known terms, names, and specific events.

   When a facility vocabulary is configured, `keyword_search` expands shorthand and
   acronyms by default (`capabilities` reports `vocabulary.expand_by_default`), and
   `semantic_search` and `hybrid_search` do too once the facility also expands its
   entries; pass `expand_query: true`/`false` to force or suppress it where it
   applies, and check `expanded_terms` for what was applied.
   `expanded_terms` lists only what was added to your query; `semantic_search` and
   `hybrid_search` can also match an entry through vocabulary terms added to the
   entry text, and `expand_query: false` does not switch that off. `keyword_search`
   also accepts `*` globs (a glob needs 3+ literal characters, e.g. `BPM*`) and
   `/regex/` tokens for control-system names.

   Every plain word must appear in an entry. Only when no entry has them all
   does `keyword_search` return the entries holding most of them, ranked, with
   `matched_terms` and `missing_terms` per entry and a `partial` diagnostic
   naming the words no hit holds. Put dates and authors in `start_date`,
   `end_date` and `author`, never in the query text (a bare `end_date` includes
   that day); join alternatives with `OR` to widen.

3. **Semantic search to broaden**: If keyword results are insufficient, use
   `semantic_search(query=...)` — finds conceptually similar entries even when
   exact terms don't match.

4. **Hybrid search for mixed questions**: If `capabilities().search_modes`
   includes `hybrid`, run `hybrid_search(query=...)` when a known term and a
   fuzzy description matter at once, or when the question is about a picture;
   otherwise skip it silently.

5. **Browse for time-based queries**: For "what happened today/this week" style
   questions, use `browse` with date range filters to explore entries
   chronologically.

6. **Discover filter options**: Use `filter_options` to find available
   authors and source systems, then refine searches with those filters.

7. **Get full details**: Use `entry_get` with an entry ID when summaries
   from search results aren't detailed enough.
