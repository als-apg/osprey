**Breaking change:** The simulator view's `seeds.json` is now `behaviours.json`
(`BEHAVIOURS_FILE`, `BEHAVIOURS_SCHEMA`, document key `behaviours`), and a
record's `nominal` and `nominal_array` are `start` and `start_array`; a view that
still holds `seeds.json`, and a behaviours document that still states `seeds` or
`nominal`, are refused with a message naming the new key.
