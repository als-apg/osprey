**Browse & Discovery**
- `browse` — List recent entries with optional filters (date, author, source)
- `filter_options` — Discover available authors and source systems
- `capabilities` — Inspect available search modes and modules at runtime
- `status` — Inspect ARIEL service health

**Entry Retrieval**
- `entry_get` — Fetch full entry details by ID
- `entries_by_ids` — Batch fetch multiple entries by ID
- `entry_screen_record` — Read a record of an entry (`record_count` in its result): the channels, values and writes of a logged screen, or the settings, channels (`connected` false: disconnected), curves and kept points of a logged tool; a tool's `source` is what `open_tool` takes as `record` to open the view again
