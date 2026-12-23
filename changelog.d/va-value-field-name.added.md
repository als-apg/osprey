The virtual accelerator answers under `<record>.VAL` for every record it
serves, on Channel Access and on PVAccess: a read, a put, a monitor and the
alarm state under that name are the record's, and a record withheld for a
stopped IOC answers under neither name. The facility file states the record
once; a channel whose address ends in `.VAL` fails `osprey facility validate`
with the channel named. The put record states the record: a put sent to
`X.VAL` is recorded under `X`.
