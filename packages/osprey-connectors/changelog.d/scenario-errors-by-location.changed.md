**Breaking change:** the simulator view's `scenarios.json` is schema
`osprey.facility.scenarios/4`: each scenario carries its resolved `errors`
(`{<model>: {targets, stated}}`) in place of `faults`, a view of schema 3 is
not read, and the engine hook `scenario_stops(wiring, errors)` receives errors
by target. Rebuild the view with `osprey build`.
