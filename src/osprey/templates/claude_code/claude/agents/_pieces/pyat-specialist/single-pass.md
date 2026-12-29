## Single-Pass Recipe

A single-pass deck is a line: the beam crosses it once, from an entrance whose
optics the model states, so a line has **no closed orbit, no tunes, no chromaticity
and no one-turn map**. Never compute or report any of those for a line: no
closed-orbit search, no one-turn trace guard, no tune or chromaticity recipe, and no
dynamic- or momentum-aperture tracking. If asked for one, say the line has none.

Propagate a line's optics and its trajectory from the input Twiss (`twiss_in`) its
model states, exactly as served:
