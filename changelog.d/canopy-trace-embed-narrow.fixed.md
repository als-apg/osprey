The CANOPY payload's Trace moves to `2ee9b99c`. In a small embedded frame the
Waveform viewer's drawing rail and legend no longer run over the plot: the
rail wraps onto as many columns as fit beside it. A Waveform page whose curves
all come from its host no longer opens the live-data connection or shows its
banner; the connection is made with the first real channel. Rebuild the
payload to pick up the new Trace.
