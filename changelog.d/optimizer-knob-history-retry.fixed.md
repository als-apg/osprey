The optimizer panel reads a knob's setpoint history again after a read that
failed, up to three more times with a longer wait each time. Before, one read
that passed the archive's time limit left the history off the knob bars until
the panel was loaded again.
