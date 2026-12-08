`Composite` takes an optional `read_clock`: the instant the keyed motion of a
read is taken at, passed on to `TextureModel` as `motion_clock`. Without it a
read takes its motion at `clock`, as before.
