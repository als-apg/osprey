**Breaking change:** The simulator view's `seeds.json` is now `behaviours.json`
(`BEHAVIOURS_FILE`, `BEHAVIOURS_SCHEMA`, document key `behaviours`), and a
record's `nominal` and `nominal_array` are `start` and `start_array`; a view that
still holds `seeds.json` is refused with a message to rebuild it.
