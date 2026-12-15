`osprey facility export mml` writes a configuration in the mml format from
the facility description: the state a start-up leaves, the data files it
reads, the values its functions read at their sites and the files of the
hardware set-up writes, each with a table that states the owner and the fact
of every value. Every value is formed from the model alone, without MATLAB,
and two runs on one model write the same bytes. The command writes no file
and exits 1 when the model does not state a value or a guarded value
disagrees with its guard.
