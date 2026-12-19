## Correct startup pattern

```bash
cat > start-test-ioc.sh << 'EOF'
#!/bin/bash
# Test IOC — isolated from production CA by exotic ports + prefix
set -euo pipefail

export EPICS_CAS_SERVER_PORT=59064
export EPICS_CAS_BEACON_PORT=59065

# Optional: restrict beacons to loopback to belt-and-suspenders isolation
export EPICS_CAS_INTF_ADDR_LIST="127.0.0.1"
export EPICS_CAS_BEACON_ADDR_LIST="127.0.0.1"

exec softIoc -d test.db
EOF
chmod +x start-test-ioc.sh
```

Launch via `at` (or similar) so the script survives the SSH session:

```bash
echo "$PWD/start-test-ioc.sh > /tmp/test-ioc.log 2>&1" | at now
```

To connect a CA client:

```bash
export EPICS_CA_SERVER_PORT=59064
# Optional: also restrict client discovery to loopback
export EPICS_CA_ADDR_LIST="127.0.0.1"
export EPICS_CA_AUTO_ADDR_LIST=NO
caget OSPREY:TEST:EXAMPLE:PV
```

---
