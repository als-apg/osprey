**Breaking change:** Two Bluesky plan-lane shapes must now add
`services.bluesky.target` (`live`, `va` or `standin`) under the profile's
`config:`, and a build without it is refused: a lane whose Channel Access
address comes from the host through `services.bluesky.env`, and a lane
fronting `bluesky.external`. Rebuild a project built before this change; until
then its bridge refuses to start writable.
