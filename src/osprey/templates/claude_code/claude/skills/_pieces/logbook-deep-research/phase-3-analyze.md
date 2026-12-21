
---

## Phase 3 — Analyze

Hydrate full entry text for the most relevant IDs and look for structure.

- Use `entry_get` (single) or `entries_by_ids` (batch) to fetch full text
  for the top candidate entries from Phase 2.
- Look for:
  - **Themes** — recurring keywords, systems, or failure modes
  - **Patterns** — clustering by time of day, shift, day-of-week, author
  - **Contradictions** — different entries describing the same event with
    incompatible details
  - **Timelines** — sequences of related events that suggest causation
  - **Gaps** — sub-questions for which no entries surfaced

Cross-reference: when the same event is described by multiple entries
(different authors, different systems), reconcile the accounts explicitly.

---
