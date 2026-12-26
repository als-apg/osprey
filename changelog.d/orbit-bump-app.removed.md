**Breaking change:** the orbit bump application is gone; OSPREY ships no
application beside its presets. A deployment that turned it on must delete
`apps/orbit-bump/` and its `apps:` entry: its copy no longer starts.
`osprey upgrade` lists both (entry `035-orbit-bump-app-removed`). The Bluesky plan
`orbit_bump_sweep` stays.

Upgrade entry: deployment/035-orbit-bump-app-removed
