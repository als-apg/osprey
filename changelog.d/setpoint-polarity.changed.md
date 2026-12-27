**Breaking change:** a `cal_factor` in a pyAT scenario no longer takes a
negative value. A magnet supply wired the wrong way is stated as
`polarity: -1`, with the factor without its sign. `osprey upgrade` rewrites a
negative factor of a magnet supply that has no `cal_offset` beside it, and
lists any other for you.

Upgrade entry: facility/009-scenario-errors-address-keys, facility/012-scenario-errors-by-location
