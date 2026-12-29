A profile can state that its deployment keeps no history:
`config: {archiver.type: no_archiver}`. `osprey build` accepts it beside a
served virtual accelerator or a live stand-in and renders no archive store,
recorder or seed job; `archiver_read` answers `no_archive` on every target, the
optimizer's knob history, the screens' trends and the channel directory show no
archive, and the `archiver_freshness` health probe skips. A profile with no
`archiver.type` is refused as before, and the refusal now names this type. A
`mongodb` service declared beside it for another database starts unseeded.
