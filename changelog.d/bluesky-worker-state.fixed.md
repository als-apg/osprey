`osprey health` warns when the Bluesky worker failed to open, instead of
saying that plans can execute. The bridge's `/health` carries it as
`worker_open` and `worker_error`.
