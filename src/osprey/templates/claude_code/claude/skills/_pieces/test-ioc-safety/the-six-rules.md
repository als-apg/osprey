## The six rules (ALL must be satisfied)

1. **Use exotic, non-standard CAS ports.** Never in the range 5064–5076 (EPICS default server + common beacon variants). The default pair is `59064`/`59065` — high enough that no production IOC in any facility's known configuration will collide. If your facility uses an unusual port range for production, pick something further away.

2. **Set BOTH server and beacon ports.** Setting only one causes the IOC to fall back to defaults for the other. The two ports that must be set:
   - `EPICS_CAS_SERVER_PORT` — where the IOC listens for CA connections
   - `EPICS_CAS_BEACON_PORT` — where the IOC sends beacons announcing its existence

3. **CA clients connecting to the test IOC must override `EPICS_CA_SERVER_PORT`.** The client-side default is 5064; without the override, clients search production CA first. Setting it is the client's responsibility, but you must state it every time you hand the user a test PV.

4. **All test PVs must use the facility's test prefix** (default: `OSPREY:TEST:`). No exceptions — not even for quick one-offs. A PV without the prefix is indistinguishable from a production PV by name; the prefix is the last line of defense if ports somehow fail to isolate.

5. **Never start `softIoc -d file.db` without explicit port env vars.** This is the most common accident. The pattern below wraps `softIoc` in a script that sets the ports first. Use the script; do not run `softIoc` directly at a shell prompt.

6. **DB file constraints:**
   - DESC fields ≤ 39 ASCII characters (EPICS limit; longer values get silently truncated).
   - No UTF-8 multibyte characters (EPICS DB parser is ASCII-only).
   - No `$(...)` in comments — the DB parser treats these as substitutions even inside `#` lines.

---
