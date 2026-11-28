**A panel tile in the Web Terminal shows that it is loading.** A thin bar
sweeps along the tile's top edge from the moment the panel is opened or
reloaded until the panel can be driven, with *Loading* and the panel's name
on a tile still blank after 0.4 s and a slow-connection line after 8 s.
`markPageReady()` now also tells the terminal
(`{type: 'osprey-page-ready', state: 'ready' | 'failed'}`), and the bar is a
design-system primitive (`.osprey-loading-bar`, `.osprey-loading`,
`loading.js`) that the start-up screen uses too.

**Loading looks the same in every panel.** `renderState(host, {loading: true,
message})` (`panel-state.js`) fills a pane that waits for its first data with
the same mark and bar, and the Logbook, Knowledge, Health, Channels,
Artifacts, Events, Bluesky and optimizer panels, the terminal's drawers
and the application template use it in place of their own spinners and bare
"Loading..." lines. A region that already shows data keeps it while it reads
again.
