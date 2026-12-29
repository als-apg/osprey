The CANOPY payload's Trace moves to `4aa10ab0`. A page that embeds the
Waveform viewer can now draw its own curves in it: a curve named `host:<id>`
is supplied by the embedding page through the `canopy:waveform-frames`
message and gets persistence, the rolling mean and statistics like a PV. The
page key `side=0` opens an embedded tool with its properties panel collapsed.
The CANOPY and PyDMConverter pins are unchanged; rebuild the payload to pick
up the new Trace.
