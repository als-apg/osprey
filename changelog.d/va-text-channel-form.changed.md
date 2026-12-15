A text channel of the virtual accelerator is served on Channel Access in the
form the facility file states. A `string` channel is short text, at most 39
bytes, served as a string as a string record or field is, so a client's string
put is held as that text. A `string` channel that states `shape: [<length>]`
is long text, served as a character array of that length. A start value that
does not fit its channel fails `osprey facility validate` with the channel
named, and a put that does not fit is refused whole. Before, every text
channel was a character array of 1,024 elements, and a string put to it was
read as a number.
