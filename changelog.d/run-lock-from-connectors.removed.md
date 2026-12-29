**Breaking change:** `osprey.runtime` and `osprey.runtime.guarded_run` no
longer export the run lock. Import its names, such as `lock`,
`guarded_run_dir`, `guarded_run_target`, `ActionContext`, `OspreyRunBusy`,
`OspreyWriteRefused`, `GUARDED_RUN_DIR` and `LOCK_FILE_NAME`, from
`osprey_connectors.run_lock`. `command_write` stays in
`osprey.runtime.guarded_run`.

Upgrade entry: none (Python API only)
