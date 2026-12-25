**Breaking change:** The `requires_osprey_version` profile key and the build's
version floor are removed. The `.gitlab-ci.yml` that `osprey scaffold ci`
writes names no OSPREY version: it installs exactly the release recorded in
`.osprey/format`, and fails with a sentence naming the fix when the stamp
records none. Run `osprey upgrade` to delete the key from `profile.yml`, its
`extends` bases inside the repository and its variant overlays, then
`osprey scaffold ci` to replace a pipeline that still pins a floor. A profile
file that still spells the key is refused with the file named.

Upgrade entry: deployment/005-retire-requires-osprey-version
