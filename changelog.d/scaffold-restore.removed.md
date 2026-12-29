**Breaking change:** a container no longer puts artifact bodies saved or
claimed from the browser back at start, and `CLAUDE_CONFIG_DIR` no longer
holds such a store. Claim an artifact into the profile with
`osprey scaffold claim` and rebuild to keep an edit.

Upgrade entry: none (runtime behaviour)
