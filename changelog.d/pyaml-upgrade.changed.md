pyAML is now 0.4.0 (`accelerator-middle-layer-apg==0.4.0.post2`). Scripts that
read through pyAML use one accessor per family, `magnet.get_array("<array>")`
and `diagnostic.bpm.get_array("<array>")`, with `.strength` and `.position` in
place of `.strengths` and `.positions`; a deployment built before this release
must be rebuilt, because its pyAML configuration names the BPM class by the
old path and its files as `${path:<file>}` where pyAML now reads `$path(<file>)`.
