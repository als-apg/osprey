Each release's changelog now lists its dependency updates: the Python packages
OSPREY requires whose locked version or requirement moved, and the packages of
the `osprey app check` toolchain. The release derives the entry from the
previous release tag, so a pull request that only bumps
`src/osprey/apps/js_check/package.json` and its lockfile no longer needs a
changelog fragment.
