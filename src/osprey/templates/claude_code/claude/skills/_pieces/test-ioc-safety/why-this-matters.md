## Why this matters

EPICS Channel Access broadcasts on UDP by default. A `softIoc` started with no port configuration binds to UDP 5064 (server) and 5065 (beacon) and sends beacons to the broadcast address. Any real IOC on the same network sees these beacons and may log warnings, attempt PV resolution against your test IOC, or in rare cases have CA client software misroute writes.

The risk is asymmetric:
- **If you're right** about isolation: nothing bad happens. Cost: two env vars.
- **If you're wrong** about isolation: a test PV name collision with a real PV can route a well-meaning analysis tool to read the wrong value — or worse, a write that happens to match a real PV name gets sent to production hardware.

**Err on the side of paranoid isolation.** Always.

---
