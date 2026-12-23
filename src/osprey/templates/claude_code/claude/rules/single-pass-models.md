---
summary: Where the answers about a served single-pass model come from
description: Sends questions about what a served single-pass model serves to its channels (rendered only when the facility serves one)
---
{single_pass_models}: what a served single-pass model serves — its beam energy, beam sizes, BPM positions, a BPM's phase (its phase advance, the quantity bpm_phase_advance) — is answered by reading those channels, listed in `data/facility_facts.md`; do not compute it on the model yourself.
