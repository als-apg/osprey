Every level is a choice among named options. Select them by the exact names
`get_options` returned for that level under the same selections above it: there
is no wildcard, and a name that is not in that list is refused, however close it
is to one that is. Never build a name from a pattern you see in other names.

### Step 3: Build channel names

Once all relevant levels have selections:
- Call `build_channels(selections)` to collect the channel addresses
- The tool returns the address each selected leaf holds

### Branching Behavior

If you select multiple options at a tree level, each will be explored separately
with its own subtree. This is important when different options have different structures.
