The Screens tab lists drafts in a Drafts section at the top of its sidebar, one
row per draft with its state, instead of as loose rows below the library. The
agent's `search_pvs` and `check` tools answer channel-name lookups from the
build's channel list, so the name check runs on every deployment instead of
being reported as skipped (canopy 763945bc, viewer d39fc18a).
