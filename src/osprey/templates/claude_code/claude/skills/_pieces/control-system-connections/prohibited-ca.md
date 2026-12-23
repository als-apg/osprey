
```python
# DO NOT use these — read and write through osprey.runtime instead
import aioca
await aioca.caget("SR:DIAG:BPM:01:POSITION:X")   # Bypasses audit logging
await aioca.caput("SR:MAG:QF:01:CURRENT:SP", 150)  # Refused at runtime: RAW_CLIENT_WRITE
import epics                                       # pyepics, if installed: the same
epics.caput("SR:MAG:QF:01:CURRENT:SP", 150)  # Refused at runtime: RAW_CLIENT_WRITE
```
