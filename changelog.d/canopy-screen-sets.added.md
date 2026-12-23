A deployment can serve CANOPY screens that a tool generates on the host and
that are not committed: `web.panels.canopy.screen_sets` maps a folder name to
a host directory, and every web terminal that shows CANOPY binds it read-only
as `screens/<folder>/` of its library. `osprey build` and `osprey validate`
judge `home_screen` and `navigation.json` against the committed library and
the declared sets together, and warn instead of refusing on a machine that
does not hold a set's directory.
