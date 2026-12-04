A simulation engine can state that a built model has readings with no value:
the optional `undefined(model)` returns `None`, or a reason and the addresses.
The composite serves those addresses with the `udf` condition, takes every
write, and puts the reason on the model's status until a write brings the
values back. A reason of `None` says the model serves what it is configured
to serve all the same: the addresses carry the condition and the status stays
the model's own. An engine without the name has no such state.
