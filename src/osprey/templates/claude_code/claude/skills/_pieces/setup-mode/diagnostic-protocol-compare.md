Compare each section:
- `config` — Does `control_system.type` match the expected connector?
- `mcp_servers` — Are all expected servers present and enabled?
- `settings` — Are permissions (allow/deny/ask) correct?
- `hooks` — Are safety hooks registered for the right matchers?
- `instructions` — Are the expected instruction pieces placed (for example `safety`, `error-handling`, `facility`)? Empty means this login has not been built.
- `agents` — Are expected agent files present?
- `skills` — Are expected skill directories present?
- `environment` — Are required `OSPREY_*` variables set?
- `workspace` — Does the workspace exist with expected subdirectories?

### Step 3 — Report

Present findings as a structured diagnostic report:

```
## Configuration Health

| Section       | Status | Notes                    |
|---------------|--------|--------------------------|
| Config        | OK/WARN/ERR | ...                |
| MCP Servers   | OK/WARN/ERR | ...                |
| Settings      | OK/WARN/ERR | ...                |
| Hooks         | OK/WARN/ERR | ...                |
| Instructions  | OK/WARN/ERR | ...                |
| Workspace     | OK/WARN/ERR | ...                |
| Environment   | OK/WARN/ERR | ...                |
```

### Step 4 — Propose Fixes

For each issue found, propose a specific fix. Classify each as:
- **Auto-fixable**: Can be resolved with `setup_patch`
- **Manual**: Requires operator action (e.g., setting environment variables, restarting services)
- **Rebuild**: Requires `osprey build` to re-render the artifact from its template

`setup_patch` refuses every protected key and records the refusal, so nothing under `control_system.`, `approval.`, `hooks.` (except `hooks.debug`), `claude_code.permissions.`, `claude_code.hooks.`, `claude_code.servers.`, `agent_data.`, `artifacts.`, `file_paths.` or `dangerously_allow_bash` is Auto-fixable: those belong to the deployment repo's profile, so they are Rebuild items — `osprey set config.<key>=<value>`, then `osprey build`.

**Inside a container image** (`OSPREY_RENDER_ZONE_READONLY=1`): nothing is Auto-fixable. Classify every config fix as Rebuild and state the exact change in the deployment's own files — which file, which key, which value (for a config key: `osprey set config.<key>=<value>` in the deployment repo) — then `osprey build` and a rebuild of the image. Do not call `setup_patch`; it refuses here.
