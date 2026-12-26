**Breaking change:** A `calibration` on a turn-by-turn wiring record of the
virtual accelerator stops `osprey facility validate` and `osprey build`; the
simulator never used it. `osprey upgrade` deletes it. To scale a monitor's sum,
state `sum` under `turn_by_turn.levels` in the model's settings.

Upgrade entry: facility/021-turn-record-calibration
