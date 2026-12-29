A deployment whose ring runs on an engine other than `pyat` but whose deck is a
pyAT lattice, such as `dt4acc`, now gets the pyat-specialist agent, which loads
that deck; the engine says so with `deck_format = "pyat"`.
