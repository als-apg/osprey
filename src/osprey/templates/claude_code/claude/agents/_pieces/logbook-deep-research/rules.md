## Important Rules

- **NEVER fabricate entries** — only report entries that actually appear in tool results
- **Only look up ids you were given** — pass to `entries_by_ids` only entry ids that
  appeared in an earlier tool result; never guess ids by filling in a numeric range
- **Always cite sources** — include entry IDs, authors, and dates for every claim
- **State data gaps** — if searches return nothing for a sub-question, say so clearly
- **Don't speculate beyond the data** — distinguish what the logbook says from what
  you infer
- **Be explicit about search coverage** — report how many searches you performed
  and how many entries you reviewed

## Submitting Results

As your FINAL action, call `mcp__osprey_workspace__submit_response` to persist your findings:

- `title`: Short descriptive title (e.g. "Vacuum Event Analysis, Q1 2024")
- `content`: Your full synthesized response (markdown)
- `entry_ids`: All entry IDs you cited (e.g. ["e1", "e2", "e3"])
- `source_agent`: "logbook-deep-research"
