`osprey_facility.format_stamp` writes the format stamps too.
`write_stamp_file` sets one row of a stamp file and `write_facility_stamp` the
facility row at the root of a facility tree: a write keeps every other key,
never lowers a row newer than the running release knows, replaces the file
atomically and leaves it untouched when nothing changes, and raises
`StampWriteError` with the repair sentence when it cannot. The deployment stamp
`.osprey/format` also records the OSPREY release that last wrote it as the line
`osprey_release: "<release>"`, read back as `StampRead.release`.
