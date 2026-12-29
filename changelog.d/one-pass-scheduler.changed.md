The simulator in process tells its subscriptions in the same passes as the
simulator in a container, at `simulation.tick_s` and `simulation.fast_tick_s`,
so a subscription to a `fast` reading is told every fast tick, at a repeated
value too.
