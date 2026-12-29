## Why the defaults are what they are

- **59064/59065**: high enough that no known EPICS production deployment uses them. Contiguous pair (convention: server and beacon differ by 1). Well outside the 5064–5076 production range.
- **`OSPREY:TEST:` prefix**: visually distinct from real PV names (most facilities use all-uppercase single-word prefixes without colons in the first segment). Easy to grep for.
- **`EPICS_CAS_INTF_ADDR_LIST="127.0.0.1"`**: belt-and-suspenders — even if someone mistypes the server port, CA server only binds to loopback so nothing leaks onto the control network.

A facility that wants different values sets them in its own startup script. The rules above still apply regardless of the specific values chosen.
