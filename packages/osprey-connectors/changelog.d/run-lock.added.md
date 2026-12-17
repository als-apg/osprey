The run lock: `osprey_connectors.run_lock` holds one read-write run per
control target, a non-blocking `flock` on `<lock directory>/<target>/run.lock`
with a holder record that names the run, so a second run on the target is
refused with `OspreyRunBusy`. It is the framework's run lock, moved so that
every driver of a run can take it without the framework. The lock directory is
`root` when given, else `OSPREY_GUARDED_RUN_DIR`, else a deployment repo's
`var/guarded_run`; with none of them the lock is refused. The module is a
stated exception to the V1 freeze: it is new and additive, and no existing
call changes. Its public names are `lock`, `held_context`, `guarded_run_dir`,
`guarded_run_target`, `target_limits_off`, `ActionContext`, `OspreyRunBusy`,
`OspreyWriteRefused`, `GuardedRunDirError` and the constants
`LOCK_DIR_ENV_VAR`, `GUARDED_RUN_DIR`, `LOCK_FILE_NAME`, `GUARDED_RUN_DIR_MODE`,
`ENV_CONTROL_IDENTITY` and `BLUESKY_PLAN_TOOL`. The holder record is a stored
format: a reader ignores a key it does not know, and a missing key is unknown.
