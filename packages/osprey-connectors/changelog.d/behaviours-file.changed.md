**Breaking change:** The simulator view's `seeds.json` is now `behaviours.json`
(`BEHAVIOURS_FILE`, `BEHAVIOURS_SCHEMA`, document key `behaviours`), and a
record's `nominal` and `nominal_array` are `start` and `start_array`; a view that
still holds `seeds.json`, and a behaviours document that still states `seeds` or
`nominal`, are refused with a message naming the new key. Rebuild the view with
`osprey build`; `osprey upgrade` brings the facility sources up to date first
(facility entries `005-behaviours-file`, `006-behaviours-file-by-hand`,
`007-behaviours-keys` and `010-behaviours-keys-by-hand`).
