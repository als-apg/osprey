**Breaking change:** a selection under `still` or `channel_faults` names the
place or the group that holds the channels, never a model; write
`{place: SR, engine_role: monitor}` where you wrote
`{model: SR, engine_role: monitor}`.
