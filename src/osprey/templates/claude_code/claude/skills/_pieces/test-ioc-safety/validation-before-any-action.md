## Validation before any action

Before starting, stopping, or reconfiguring a test IOC, verify:

```bash
# 1. The startup script sets BOTH ports
grep -E "EPICS_CAS_(SERVER|BEACON)_PORT" start-test-ioc.sh

# 2. Chosen ports are outside the production-CA range
python3 -c "
import re
text = open('start-test-ioc.sh').read()
def port(name):
    m = re.search(rf'{name}=(\d+)', text)
    assert m, f'{name} is not set — REFUSE'
    return int(m.group(1))
s, b = port('EPICS_CAS_SERVER_PORT'), port('EPICS_CAS_BEACON_PORT')
assert s not in range(5064, 5077), f'EPICS_CAS_SERVER_PORT {s} is in production CA range — REFUSE'
assert b not in range(5064, 5077), f'EPICS_CAS_BEACON_PORT {b} is in production CA range — REFUSE'
assert s != b, 'server and beacon ports must differ'
print(f'ports OK: server={s}, beacon={b}')
"

# 3. Every record name in the DB carries the facility's test prefix
#    (default OSPREY:TEST: — substitute yours if the facility uses another)
grep -E '^\s*record\(' test.db | grep -v 'OSPREY:TEST:' && echo "unprefixed PV — REFUSE" || echo "prefix OK"
```

If any of these fail, **refuse the action and tell the user what to fix.** Do not try to be helpful by "working around" a port conflict — catching port conflicts is the entire purpose of these rules.

---
