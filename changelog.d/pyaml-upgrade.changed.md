**Breaking change:** pyAML is now 0.4.0 (`accelerator-middle-layer-apg==0.4.0.post2`).
Scripts that read through pyAML use one accessor per family,
`magnet.get_array("<array>")` and `diagnostic.bpm.get_array("<array>")`, with
`.strength` and `.position` in place of `.strengths` and `.positions`. A
deployment built before this release must be rebuilt: pyAML no longer reads its
old configuration.

Upgrade entry: deployment/056-pyaml-names
