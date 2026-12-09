# Open XAL linac reference data

A public subset of the Open XAL repository
(<https://github.com/EuropeanSpallationSource/openxal>, BSD 3-Clause, see
`LICENSE.txt`) at commit `a43c101649c08c5477b20cfe2f7021690cd10e8d`: one proton
linac deck, the three one-dimensional RF field maps it names, and four TraceWin
reference runs with the Open XAL probe that starts each of them. The PyORBIT3
engine's acceptance tests track the deck and compare against the runs; the
engine package itself never reads these files.

Every file is a byte copy of the upstream file named below. `sources.sha256` pins
them; a copy that no longer matches is fixed by a re-copy and a re-pin, never by
an edit. Nothing here comes from any other snapshot of the deck.

| File | Upstream path (under `extensions/jels/src/`) | What it is |
|------|----------------------------------------------|------------|
| `main.xdxf` | `main/resources/xal/extension/jels/main.xdxf` | The deck. Byte-identical to `test/resources/xal/extension/jels/lattice0/main.xdxf`, the deck the runs sit beside |
| `Field_Maps/1D/HB_W_coupler.edz` | `test/resources/xal/extension/jels/lattice0/Field_Maps/1D/HB_W_coupler.edz` | On-axis Ez of one cavity family, kept at the path the deck's `fieldMapFile` names |
| `Field_Maps/1D/MB_W_coupler.edz` | `test/resources/xal/extension/jels/lattice0/Field_Maps/1D/MB_W_coupler.edz` | The same for a second family |
| `Field_Maps/1D/Spoke_W_coupler.edz` | `test/resources/xal/extension/jels/lattice0/Field_Maps/1D/Spoke_W_coupler.edz` | The same for a third family |
| `tracewin.N.out` | `test/resources/xal/extension/jels/lattice0/tracewin.N.out` | TraceWin envelope output of run N |
| `probe.N.xml` | `test/resources/xal/extension/jels/lattice0/probe.N.xml` | The Open XAL envelope probe that starts run N |
| `LICENSE.txt` | `LICENSE` (repository root) | The BSD 3-Clause licence these files are redistributed under |

## The runs

All four start at the deck's `MEBT` sequence (deck s = 7.050972 m) and end at
the end of the `MEBT-A2T` combo sequence: TraceWin `z` runs from 0 to
595.5469 m, so deck s = z + 7.050972 m. The probe states the start of every
run, identical except where the table says otherwise.

| Run | Current | Initial centroid | What it tests |
|-----|---------|------------------|---------------|
| 0 | 0 mA | on axis | Design optics, no space charge |
| 5 | 0 mA | x = y = z = +0.1 mm | Steering response to an offset beam |
| 6 | 0 mA | x = y = z = -0.1 mm | The same, mirrored |
| 8 | 62.5 mA | on axis | Space charge at the design current |

The shared initial beam, as `probe.N.xml` states it:

- protons, rest energy 938.272029 MeV, kinetic energy W = 3.6217853 MeV,
  bunch frequency 352.21 MHz;
- Twiss parameters, beta in m (Open XAL's longitudinal coordinates for z):

  | Plane | alpha | beta | rms emittance (geometric, m·rad) |
  |-------|-------|------|----------------------------------|
  | x | -0.051805615 | 0.20954703 | 3.269287860499322e-5 |
  | y | -0.30984478 | 0.37074849 | 3.253954993516753e-5 |
  | z | -0.48130325 | 0.92564505 | 4.6030118341948327e-5 |

- runs 5 and 6 add a `centroid` of `(x, x', y, y', z, z', 1)` in m and rad,
  which the TraceWin file's first row shows as x0 = y0 = ±0.1 mm and a phase
  p0 = ∓0.4827541 deg.

## Reading `tracewin.N.out`

Ten header lines, then one whitespace-separated row per element boundary.
Line 1 names the scalars on line 2 (`mc2(MeV) freq(MHz) Z I(mA) npart`); lines
3 to 9 state the units (sizes and positions in mm, angles in mrad, phases in
deg, energies in MeV, transverse emittances in mm·mrad normalised and the
longitudinal one in deg·MeV); line 10 starts with
`##` and names every column, the first being the row number. Rows repeat the
same `z` on both sides of a zero-length element. The reader is
`tests/engines/pyorbit_acceptance/tracewin.py`.

## Gate paths

The acceptance gates name their paths by the deck's own ids: Gate A is the
sequence list `[MEBT, DTL]` (it ends before the first field-map cavity), Gate B
is the combo sequence `MEBT-A2T` (the whole run).

## Regenerating

```
git clone --filter=blob:none --no-checkout \
    https://github.com/EuropeanSpallationSource/openxal.git openxal
cd openxal
J=extensions/jels/src
L=$J/test/resources/xal/extension/jels/lattice0
OUT=<path to tests/fixtures/openxal_linac>
git show a43c101649:LICENSE > $OUT/LICENSE.txt
git show a43c101649:$J/main/resources/xal/extension/jels/main.xdxf > $OUT/main.xdxf
for f in HB_W_coupler MB_W_coupler Spoke_W_coupler; do
    git show a43c101649:$L/Field_Maps/1D/$f.edz > $OUT/Field_Maps/1D/$f.edz
done
for n in 0 5 6 8; do
    git show a43c101649:$L/tracewin.$n.out > $OUT/tracewin.$n.out
    git show a43c101649:$L/probe.$n.xml > $OUT/probe.$n.xml
done
cd $OUT
find . -type f ! -name README.md ! -name sources.sha256 | sed 's|^\./||' \
    | LC_ALL=C sort | xargs shasum -a 256 > sources.sha256
```

`tests/engines/pyorbit_acceptance/test_fixture_data.py` checks the pins, the
pre-commit size cap and that both gate paths resolve.
