## Decision tree for common requests

| User says... | You do... |
|--------------|-----------|
| "Start the test IOC" | Read this file → validate → run startup script |
| "Add a PV to the test IOC" | Edit DB file following rules above → restart IOC |
| "I'm getting weird CA errors" | Check `pgrep softIoc` for stray IOCs on default ports — that's almost always the root cause |
| "Can I use port 5064 just this once?" | **No.** Not negotiable. Refuse and explain |
| "I want to test against production PVs" | That's not a test IOC; use the read-only production connection. A test IOC is for isolated simulated PVs only |
| "The test IOC works but production IOCs started warning" | Stop the test IOC immediately. Check its port config — something is misconfigured. Do not restart until you know why |
| "Our facility uses DOOCS / TANGO, not EPICS" | This skill does not apply. Refuse and explain |

---
