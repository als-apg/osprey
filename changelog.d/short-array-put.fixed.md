The virtual accelerator takes a put of fewer elements than a numeric array
channel holds, on Channel Access and on PVAccess: the put elements are held
first and zeros after them, which is what a read of the full element count
shows on a real array record after such a put. Before, the put was refused
unless it carried exactly the channel's length. One bare number counts as a
put of one element. A put of no element stays refused, and so does a put of
more elements than the channel holds. Two differences from a real array record
remain: the channel keeps its fixed length, so a PVAccess client reads the
zeros too where a record gives it the put elements alone, and a longer put
over PVAccess is refused whole here where a record cuts it to its length.

A PVAccess put of another element count than the channel's that is not filled
is refused where it enters the server; before, it ended the server's run loop.
