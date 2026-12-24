The CANOPY payload's Trace moves to `468d0730`. The Waveform viewer's hover box
reads one x: one row for each curve's latest shot and one for each reference,
with the value at four significant digits and its unit. Overlaid earlier shots
no longer add a row each, and the Y axes no longer add blocks of their own. An
axis end that is not a tick keeps its label, and a regular tick label that would
touch it is left out. Rebuild the payload to pick up the new Trace.
