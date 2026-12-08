The `lattice` app shows a served model whose path does not close as a single
pass: its beam profile and BPM readings (positions and the phase advance from
the upstream BPM), read fresh from the simulator at `read_at`, with no energy
and no tunes. The agent's facility facts list each such model's served
channels, and the agent answers its questions by reading them or with the
Lattice tools instead of computing on the model.
