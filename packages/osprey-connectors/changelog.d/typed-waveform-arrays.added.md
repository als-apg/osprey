The texture model builds a waveform channel's variable in the channel's
`element_type` and reads it in that type. A seed's `nominal_array` names an
array file under the view, which `TextureModel` loads from its new `view_dir`
argument without unpickling; `SimulatorView.seed_array` gives its path. The
view reader takes `seeds.json` of schema `osprey.facility.seeds/3` beside
`/2`. `values.coerce` takes `element_type` and refuses a waveform element that
is no whole number for an integer type or lies outside the type's range.
