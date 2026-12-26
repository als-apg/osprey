**Breaking change:** a channel listed under `also` states only its place, its
names, its label and its description. It has the role, type, unit and every other
fact of the address it stands with, and the build stops when it states one itself.
`osprey upgrade` deletes the facts that repeat that address and lists the others.
Such a channel no longer gets a description composed from its signal.

Upgrade entry: facility/024-further-address-facts, facility/025-further-address-facts-by-hand
