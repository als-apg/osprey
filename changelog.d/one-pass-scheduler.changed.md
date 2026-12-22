The simulator in process tells its subscriptions by the same passes as the
simulator in a container: it reads `simulation.fast_tick_s` and each reading's
`refresh`, and the build refuses `evolve` and `response_delay_ms` on a
deployment whose `va` runs in its container. In process, a subscription to a
`fast` reading is now told every `simulation.fast_tick_s`, at a repeated value too.
