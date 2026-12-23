---
summary: Where the main session finds how to measure and correct through pyAML
description: Points the main session at the pyaml-tools skill before it measures, and says how a correction is computed and written
---
Measure an orbit, dispersion, tune or chromaticity response, or the chromaticity, only with `mcp__python__pyaml_measure`, never by stepping setpoints through `mcp__python__execute`; open the `pyaml-tools` skill first.
Correct the tune or the chromaticity with `mcp__python__pyaml_correct`, which computes read-only; show the operator the numbers, then write them with `mcp__python__pyaml_apply`, which holds the run lock.
