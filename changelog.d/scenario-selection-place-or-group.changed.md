**Breaking change:** a selection under `still` or `channel_faults` names the
place or the group that holds the channels, never a model; write
`{place: SR, engine_role: monitor}` where you wrote
`{model: SR, engine_role: monitor}`. `osprey upgrade` replaces a selection
by model under `still` with the addresses it selected (facility entry
`013-scenario-servers-and-selections`). It lists, by file and line, each one the
facility's own files do not answer, such as one by `engine_role` or `plane`, for
you to choose its place or group (`015-scenario-selection-place-or-group`).

Upgrade entry: facility/013-scenario-servers-and-selections, facility/015-scenario-selection-place-or-group
