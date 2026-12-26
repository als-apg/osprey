**Breaking change:** The simulator container reads its periods from `VA_TICK_S` and `VA_FAST_TICK_S` (were `VA_POLL_INTERVAL_S` and `VA_FAST_INTERVAL_S`), the names of `simulation.tick_s` and `simulation.fast_tick_s`; a container started with an old name is refused with a message naming the new one. Run `osprey build` to render the compose file again.

Upgrade entry: none (written by the build)
