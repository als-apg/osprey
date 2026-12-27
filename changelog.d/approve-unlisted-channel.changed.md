A program's write request on a channel the limits database does not list can be
approved where `limits_checking.mode` is `optional`, or limits checking is off.
The web terminal's card and `osprey write-authorization approve` mark such a
channel "no known limits". A limit on one side only now binds on that side; such
a channel used to be refused.
