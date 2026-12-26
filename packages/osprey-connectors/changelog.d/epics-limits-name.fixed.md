On EPICS a write to `X.VAL` is held to the limits of `X`, and a write to `X` to
those of `X.VAL`. In optional mode such a write went out with no limits. A limits
file with two entries for one record refuses every write to that record.
