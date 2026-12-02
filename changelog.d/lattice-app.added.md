A `lattice` app ships, off by default (`--set 'apps.lattice={}'`): optics,
chromaticity, dynamic and momentum aperture and tune footprint of the
facility's decks, each computed once per deployment and cached. The facility
chooses the analyses, their settings and deadlines, and the engine per model
(pyAT, elegant, or its own command, which may live in the deployment's
repository). An engine's `runtime` block (MPI ranks, niceness) reaches the
engine without changing any result's cache key. The agent reads the same
results with `lattice_state`, `lattice_result` and `lattice_export`.
