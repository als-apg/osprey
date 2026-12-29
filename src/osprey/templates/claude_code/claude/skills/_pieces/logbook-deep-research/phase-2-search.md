## Phase 2 — Search

Run multiple searches per sub-question. Cover every applicable tool. **Empty
results are findings, not dead ends.**

### 2a. Keyword search

- Use `keyword_search` for known terms, identifiers, error codes, and
  exact phrases the user supplied.
- Try multiple formulations: synonyms, term order variations,
  operator-vs-event vocabulary.
- When a facility vocabulary is configured, `keyword_search` expands shorthand
  and acronyms by default (`capabilities` reports `vocabulary.expand_by_default`);
  pass `expand_query: true`/`false` to force or suppress it, and check
  `expanded_terms` for what was applied. It also accepts `*` globs (3+ literal
  characters, e.g. `BPM*`) and `/regex/` tokens for control-system names.
- Every plain word must appear in an entry. Only when no entry has them all
  does `keyword_search` return entries holding most of them, ranked, with
  `matched_terms`/`missing_terms` and a `partial` diagnostic naming the words
  no hit holds. Put dates and authors in `start_date`/`end_date`/`author`,
  never in the query text (a bare `end_date` includes that day); join
  alternatives with `OR` to widen.

### 2b. Semantic search

- Use `semantic_search` to catch entries whose vocabulary doesn't match
  the user's wording (e.g. "beam loss" vs "lost beam" vs "trip").
- If `capabilities()` showed semantic is unavailable, skip this and note
  the gap in the final report.
- Pass `exclude_entry_ids` to skip IDs already returned by Phase 2a to
  avoid duplicate review.

### 2c. Hybrid search

- If `capabilities().search_modes` includes `hybrid`, run `hybrid_search`
  for sub-questions where a known term and a fuzzy description matter at
  once, or that are about a picture; otherwise skip it silently.
