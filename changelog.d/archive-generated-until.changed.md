**Breaking change:** The stored archive's manifest names the instant its
generated history ends `generated_until` (was `seeded_at`); a store that still
states `seeded_at` is rebuilt by `osprey up` and refused by a window rewrite,
which names `osprey sim apply` as the remedy. `osprey upgrade` says so in
deployment entry `037-archive-generated-until`; there is no file to change.
The rebuild discards samples the archiver recorded in that store; pass
`--keep-archiver-base` to `osprey up` to put it off.

Upgrade entry: deployment/037-archive-generated-until
