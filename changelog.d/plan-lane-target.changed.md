**Breaking change:** Two Bluesky plan-lane shapes must now add
`services.bluesky.target` (`live`, `va` or `standin`) under the profile's
`config:`, and a build without it is refused: a lane whose Channel Access
address comes from the host through `services.bluesky.env`, and a lane fronting
`bluesky.external`. The build also refuses a Channel Access lane that has no
address, a host address passed to a lane the build addresses itself, and a
target that names another machine than the build wires the lane to.
`osprey upgrade` lists each of these for you to settle (deployment entry
`044-plan-lane-target`). Rebuild a project built before this change; until then
its bridge refuses to start writable.

Upgrade entry: deployment/044-plan-lane-target
