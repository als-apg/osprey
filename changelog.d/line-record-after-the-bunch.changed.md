On a `single_pass` pyat model with a `turn_by_turn` block, the samples after
the last tracked turn now read no beam, because the bunch passes a line once.
A ring's samples there still read the beam as the last turn left it.
