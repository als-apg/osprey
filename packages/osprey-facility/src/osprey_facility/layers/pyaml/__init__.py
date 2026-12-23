"""The pyaml layer: a pyAML configuration imported as facility sources.

:mod:`~osprey_facility.layers.pyaml.reading` reads the configuration through
pyAML's own loader and lattice linker, :mod:`~osprey_facility.layers.pyaml.mapping`
turns what it read into records and a report, and
:mod:`~osprey_facility.layers.pyaml.importer` writes them under
``imported/pyaml/``. A pyAML configuration describes itself, so the layer has
no mapping document of its own: what each pyAML type becomes is fixed in
:mod:`~osprey_facility.layers.pyaml.mapping`.
:mod:`~osprey_facility.layers.pyaml.kicks` copies a lattice so pyAML reads its
kicks, for the engines.
"""
