A periodic model of the virtual accelerator takes a write that leaves it
without a closed orbit, as a supply takes its set point. The setting reads
what was written, the orbit and optics readings read NaN with the undefined
alarm, and the model's status channel carries the solve's reason; the next
write that gives a closed orbit clears all three. Before, such a write was
refused and the setting kept its last value, so a load whose settings are
stable only together did not land whole. A ring with turn-by-turn settings
keeps the status `ok` in that state, and only its orbit and optics readings
carry the alarm. A start state with no closed orbit is still refused at the
build of a ring that is not turn-by-turn. The response-matrix plan ends, with
its correctors restored, at the first point whose reading is not finite,
instead of recording it.
