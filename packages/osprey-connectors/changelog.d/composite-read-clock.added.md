`Composite` takes an optional `read_clock`: the instant the keyed motion of a
read is taken at. Without it a read takes its motion at `clock`, as before.
The argument is a stated exception to the V1 freeze: it is optional and
keyword-only, and no existing call changes.
