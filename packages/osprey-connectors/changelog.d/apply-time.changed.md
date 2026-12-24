**Breaking change:** the active-scenario file records its apply time as
`applied_at=` and an `anchor=` line is refused, `write_active_state` and
`archive.build` take `applied_at` and `applied_at_s`, and
`series.anchored_instant` is `series.placed_instant`.
