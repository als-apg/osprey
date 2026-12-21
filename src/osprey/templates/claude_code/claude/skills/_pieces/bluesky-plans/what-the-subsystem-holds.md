## What the subsystem holds

- **Plans.** Named, reusable measurement procedures. Each one declares the
  parameters it takes, the channels it reads, and the channels (if any) it
  moves. `list_plans` is the catalog; `list_devices` is the set of names a
  plan's channel parameters must be filled from.
- **The shared draft.** One server-side staging area holding a plan name and
  its arguments. The OSPREY agent edits it with `set_draft`, and the human sees
  every edit live in their plan panel. Editing the draft runs nothing.
  `get_draft` reads it back; `clear_draft` discards it.
- **The queue.** `queue_add(draft_revision)` puts exactly the draft the human
  can see — pinned at that revision — into the queue and stops there.
  `queue_start` is what begins real motion. `queue_list` and `queue_status`
  are the reads; `queue_stop` halts the queue after the running item finishes,
  and `stop_run` aborts the plan already in motion.
- **Run results.** `list_runs` lists the runs the queue knows about — queued,
  running and recent. `get_run` reports one run's lifecycle status,
  `get_run_data` reads a bounded window of its data, and `get_run_figure`
  returns the plan's own view of what it measured.

So a plan reaches the machine along exactly one path: `set_draft` → the human
reviews it in the plan panel → `queue_add(draft_revision)` → `queue_start` →
read the result back with `get_run_data`. There is no shortcut through that sequence, and stepping
a setpoint by hand is not a substitute for it.

---
