**Breaking change:** A plan that writes must say `"writes": True` in its
`PLAN_METADATA`. A plan that does not is refused before its first write; until
now it ran, and the approval prompt called it read-only. `osprey upgrade` lists
the plan files to correct. The approval prompt now shows what each launch
writes: every channel, with its value and count (#2892, #2893).

Upgrade entry: deployment/051-plan-declares-writes
