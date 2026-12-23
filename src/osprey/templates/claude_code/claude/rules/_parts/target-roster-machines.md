## Which Control Target You Are Talking To

Up to three control targets: **live**, the real accelerator (kind `real`);
**va**, a simulation answering the same channel names (kind `virtual`);
**standin**, a soft IOC run with the real machine's limits and prompts. The
stand-in shows as **Rehearsal — nothing moves** (kind `rehearsal`) only while
this deployment has actually stood it up; otherwise it shows as **Live —
writes move hardware** (kind `real`).

One is active for the login; every approval prompt names it, and the login
may already be on another target. `control_target` reports the roster and is the authority on what
exists and is active; never infer either from config, an earlier endpoint or a
channel that answered. Only `control_target_set`, approval-gated, switches
control targets. A denied channel stays denied on every control target;
switching never unlocks it.
