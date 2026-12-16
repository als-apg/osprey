The texture model builds a waveform channel's variable in the channel's
`element_type` and reads it in that type; a seed's `nominal_array` names an
array file under the view, loaded without unpickling. The view reader takes
`seeds.json` of schema `osprey.facility.seeds/3` beside `/2`. The additions to
the public API are a stated exception to the V1 freeze: each is optional and
additive, and no existing call, record or view changes. They are the keys
`ChannelRecord.element_type` and `SeedRecord.nominal_array`, the field
`Channel.element_type` (`None` unless the view states it), the method
`SimulatorView.seed_array`, the constants `ARRAYS_DIR` and
`SEEDS_ARRAYS_SCHEMA`, and two optional arguments: `TextureModel` takes
`view_dir`, keyword-only, the directory a seed's array is read from, and
`values.coerce` takes `element_type`, which refuses a waveform element that is
no whole number for an integer type or lies outside the type's range.
