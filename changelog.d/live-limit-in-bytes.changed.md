**Breaking change:** The bridge limits a run's live data in bytes, with
`bluesky.live_max_bytes_per_run`, 20000000 by default. The build refuses the
limit in rows it replaces, `live_max_rows_per_run`, in the `bluesky:` block and
under `services.bluesky` in `config:`.

Upgrade entry: deployment/045-live-rows-to-bytes
