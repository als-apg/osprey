OSPREY now needs pyAML `accelerator-middle-layer-apg` 0.4.0.post2, whose configuration
names a file as `$path(<file>)`; a deployment built before this release must be
rebuilt, because its pyAML view still writes `${path:<file>}`.
