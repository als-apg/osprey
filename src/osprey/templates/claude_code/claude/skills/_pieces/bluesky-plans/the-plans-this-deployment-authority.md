**Whatever this listing shows, `list_plans` is the authority.** Call it before
any `set_draft`. The listing is for choosing a plan, never for acting on one,
and it can be both incomplete and stale:

- The listing is a **snapshot taken at build time**. Plans registered since the
  build, plans authored during this session, and plans supplied through the
  older `bluesky.plan_module` configuration are all absent from it.
- The listing is **metadata-level**. It reads each plan file's declared
  metadata and nothing more, while the bridge's loader also rejects a plan
  whose `build_plan` is missing or not callable, whose `PARAMS` are malformed,
  or that declares it moves the machine without naming a movable channel. A
  plan listed here may therefore be quarantined at load and never appear in
  `list_plans` at all.
- The deployed bridge may run a **pinned image** whose plan files differ from
  the ones the build host saw.

---
