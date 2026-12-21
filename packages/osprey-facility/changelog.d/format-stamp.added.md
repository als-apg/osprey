The facility tree carries a format number. `osprey_facility.format_stamp`
reads it from `.osprey-format` at the root of the facility tree and names the
current facility format, the largest numbered entry folder the package ships;
`osprey_facility.ledger` loads and checks those entry folders. The package
ships the entries that bring a tree to facility format 2. The stamp is not a
source: it never changes the facility digest or the built `facility.json`.
