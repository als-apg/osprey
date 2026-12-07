Every `osprey build` now writes `build/settings-sources.json`, naming for each
key of the rendered `config.yml` where it came from — a profile file and
line, a preset, a build step, or the framework default. It holds no values.
