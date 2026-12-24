**Breaking change:** a selection under `still` or `channel_faults` names the
place or the group that holds the channels, never a model; write
`{place: SR, engine_role: monitor}` where you wrote
`{model: SR, engine_role: monitor}`. `osprey upgrade` lists each selection that
still names a model, for you to choose its place or group (facility entry
`014-scenario-selection-place-or-group`).
