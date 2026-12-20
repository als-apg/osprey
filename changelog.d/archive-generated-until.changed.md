**Breaking change:** The stored archive's manifest names the instant its
generated history ends `generated_until` (was `seeded_at`); a store that still
states `seeded_at` is rebuilt by `osprey up` and refused by a window rewrite,
which names `osprey sim apply` as the remedy.
