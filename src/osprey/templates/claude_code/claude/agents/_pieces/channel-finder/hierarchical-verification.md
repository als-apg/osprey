### Verification

`build_channels()` returns only the addresses that exist in the database, each once.
`invalid_count` and `invalid_examples` are selection combinations that hold no channel,
not addresses missing from the database.
