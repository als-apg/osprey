The `no_archiver` archiver type (`types.NO_ARCHIVER`) is the archive of a
deployment that keeps no history: its connector dials nothing, every read is
the empty frame, no channel is archived, and `archive_targets` gives it no
control target, so `archive_withheld` is true for every target.
