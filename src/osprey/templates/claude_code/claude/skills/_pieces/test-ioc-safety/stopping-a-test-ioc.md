## Stopping a test IOC

```bash
# Find it
pgrep -fa "softIoc.*test.db"

# Stop cleanly (SIGTERM first, SIGKILL if it doesn't exit)
pkill -f "softIoc.*test.db" || true
sleep 1
pkill -9 -f "softIoc.*test.db" 2>/dev/null || true
```

Always verify it's gone:
```bash
pgrep -fa "softIoc" && echo "⚠ IOC still running" || echo "✓ stopped"
```

A lingering test IOC on the wrong ports is the exact failure mode these rules are designed to prevent.

---
