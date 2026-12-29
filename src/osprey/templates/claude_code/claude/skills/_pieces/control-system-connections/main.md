# Control System Connections — {protocol_long}

Python that touches the control system uses the `osprey.runtime` API. Direct
use of {protocol_name} libraries is **prohibited** because it bypasses the
safety layers (limits checking, write confirmation, approval).

### Allowed

```python
from osprey.runtime import read_channel, write_channel
value = read_channel("SR:DIAG:BPM:01:POSITION:X")
write_channel("SR:MAG:QF:01:CURRENT:SP", 150.0)
```

### Prohibited
