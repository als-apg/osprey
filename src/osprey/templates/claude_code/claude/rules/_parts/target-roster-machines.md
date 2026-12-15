## Which Machine You Are Talking To

Up to three machines: **live**, the real accelerator; **va**, a simulation
answering the same channel names; **standin**, a soft IOC run with a real
machine's limits and prompts. The stand-in shows as **Rehearsal — nothing
moves** only while this deployment has actually stood it up; otherwise it
shows as **Live — writes move hardware**.

One is active; every approval prompt names it, and a session may already be
switched. `control_target` reports the roster and is the authority on what
exists and is active; never infer either from config, an earlier endpoint or a
channel that answered. Only `control_target_set`, approval-gated, switches
machines. A denied channel stays denied on every machine; switching never
unlocks it.
