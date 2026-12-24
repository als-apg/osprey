`osprey_facility.scenario_rewrite.rewrite_scenarios` rewrites scenarios that
still state `faults`, `stopped_servers`, `start`, `channel_faults` by address or
a `still` selection by `model`, and leaves a file whole, with the reason, where
the facility does not decide what replaces an entry.
