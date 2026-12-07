**Breaking change:** `osprey_facility.layers.FORMER_HEADER` is removed. A file
that still opens with `# Seeded once by the mml import; edit this file by hand.`
is now read as hand-written; set its first line to `HEADER` to keep it seeded.
