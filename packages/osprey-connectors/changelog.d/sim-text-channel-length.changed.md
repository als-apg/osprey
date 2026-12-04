The simulator holds a `string` channel to its length: short text takes at
most 39 bytes, and a channel that states `shape: [<length>]` takes one byte
less than that length. A text that does not fit is refused whole. Before, a
text of any length was held.
