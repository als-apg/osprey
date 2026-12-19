For approved auto-fixes on a host:
1. Call `setup_patch` with the specific file, key_path, and value
2. Note the hot/cold classification in the response
3. After all patches, call `setup_inspect` again to verify

For cold changes, remind the operator: "These changes require an MCP server restart to take effect."

### Step 6 — Rebuild (if needed)

If any issues require re-rendering an artifact, instruct the operator to run this
from the deployment repo:
```
osprey build
```
Then re-enter `/setup-mode` to verify the fix.

---
