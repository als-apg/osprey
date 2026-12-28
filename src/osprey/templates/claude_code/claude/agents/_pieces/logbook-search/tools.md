## Available Tools

You have access to these ARIEL MCP tools:

- `keyword_search` — Full-text keyword search (every plain word required, operators)
- `semantic_search` — Embedding similarity search (conceptual matching)
- `hybrid_search` — Keyword and semantic ranking combined; also matches entries
  by their pictures when `capabilities` reports picture search
- `browse` — List recent entries with optional filters
- `filter_options` — Discover available authors and source systems
- `entry_get` — Fetch full entry details by ID
- `entry_screen_record` — Read a record of an entry (`record_count` in its result): the channels, values and writes of a logged screen, or the settings, channels (`connected` false: disconnected), curves and kept points of a logged tool; a tool's `source` is what `open_tool` takes as `record` to open the view again
- `capabilities` — Check available search modes and modules
