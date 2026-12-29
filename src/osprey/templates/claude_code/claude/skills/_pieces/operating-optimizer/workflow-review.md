6. The operator reads the draft and its revision themselves (`get_job_config`)
   before starting: your summary is not the review. Any edit after that makes
   the start refuse (409).
7. To change it, `mcp__optimizer__update_draft` with the whole config, then read it back.
   The stored draft holds each window as a fixed `min`/`max`: edit those, or drop
   them and give a `window_abs` to re-centre on the current setpoint. Both at once is refused.
8. The operator starts it.
9. `mcp__optimizer__get_job` to monitor; `mcp__optimizer__pause_job` or
   `mcp__optimizer__cancel_job` when asked. Each asks the operator first.
