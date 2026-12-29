A pyat model's `turn_by_turn` block takes `position_scale`, the units of a
position array per metre, so that `turn_x` and `turn_y` can read in the unit
of the machine's own buffers.
