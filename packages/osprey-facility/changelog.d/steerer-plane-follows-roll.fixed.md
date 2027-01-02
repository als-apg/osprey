**Breaking change:** a wiring record's `plane` follows the roll of the element
it steers: the build takes it from the engine's optional `steered_planes()`
where the deck turns a kick out of the element's own axis. The steerer moves to
the `hcor` or `vcor` role of the plane it steers, or to neither when it steers
both evenly, and the build stops when that empties a role a measurement kind
needs.

Upgrade entry: deployment/059-steerer-role-follows-roll
