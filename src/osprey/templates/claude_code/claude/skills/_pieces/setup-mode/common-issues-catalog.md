## Common Issues Catalog

### 1. MCP Server Won't Start
**Symptoms**: Tool calls fail with connection errors.
**Check**: `setup_inspect` → `mcp_servers` section. Verify server entries exist in `.mcp.json`.
**Fix**: Usually missing `OSPREY_CONFIG` env var or wrong path.

### 2. Writes Blocked
**Symptoms**: `channel_write` rejected.
**Check**: `setup_inspect` → `config.control_system.writes`, one of three tier values. While it is `never`, every write is refused. While it is `asked` or `allowed`, the login's own write switch for the machine the session is on decides each write: at off the write is refused, at asked a person approves it first, at allowed it runs without a prompt. The operator sets the position from the web terminal's control-target chip, and the tier is the furthest it goes — under an `asked` tier a switch set to allowed behaves as asked.
**Fix**: `control_system.*` is a protected key — `setup_patch` refuses it and records the refusal. The change belongs to the deployment repo: write `control_system.writes: asked` or `control_system.writes: allowed` in the profile or tier file that renders this agent (`osprey set` only lowers it). Then `osprey build` and restart the agent (cold change: the connector and the enforced `permissions.deny` list still refuse writes until then).

### 3. Missing Safety Hooks
**Symptoms**: Writes proceed without approval prompts.
**Check**: First the switch: a machine at allowed runs its writes without a prompt by design — that is the position doing its job, not a missing hook; move it to asked from the chip to be asked again. Otherwise `setup_inspect` → `hooks.PreToolUse`. Look for `osprey_approval.py` matcher.
**Fix**: Run `osprey build` to regenerate hooks from template.

### 4. Permission Denied on Tools
**Symptoms**: Tools blocked by settings.
**Check**: `setup_inspect` → `settings.permissions`. Verify tool is in `allow` or `ask` list.
**Fix**: Run `osprey build` or manually add to settings.json (cold change).

### 5. Workspace Not Found
**Symptoms**: Artifact/memory tools fail.
**Check**: `setup_inspect` → `workspace.exists`.
**Fix**: Create workspace directory: `mkdir -p {agent_data_root}/{data,plots,memory,artifacts,screenshots,results}`.

### 6. Environment Variables Missing
**Symptoms**: Config not found, wrong project root.
**Check**: `setup_inspect` → `environment`. Look for missing `OSPREY_CONFIG`.
**Fix**: Set in `.env` file or shell profile (manual — cannot auto-fix env vars).

---
