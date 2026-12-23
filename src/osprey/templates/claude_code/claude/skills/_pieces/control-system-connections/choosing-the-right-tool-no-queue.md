- **Multi-setting measurements** — no queue is configured in this deployment.
  Pick the form that fits the work: a few writes can be separate `channel_write`
  calls; a longer sequence of settings and reads, such as a scan, is usually
  clearer as one `execute` script through `osprey.runtime`, which the operator
  reviews and approves as a whole.
