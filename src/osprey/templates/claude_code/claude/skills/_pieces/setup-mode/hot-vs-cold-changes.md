## Hot vs. Cold Changes

| Change | Type | Effect |
|--------|------|--------|
| `control_system.writes` | Cold | The tier's write ceiling, `never`, `asked` or `allowed`, for every control target this deployment has: the furthest switch position (off, asked or allowed) a login may pick. Hooks re-read on each call, but the connector caches it at launch and `permissions.deny` is not regenerated — needs `osprey build` + restart |
| `control_system.limits_checking.enabled` | Hot | Hooks re-read on each call |
| `control_system.limits_checking.mode` | Hot | Hooks re-read on each call |
| `control_system.connector.<type>.limits_checking.*` | Hot | Per-connector-type limits-checking posture, which answers instead of the keys above for that type — hooks re-read on each call |
| `approval.enabled` | Hot | Hooks re-read on each call; false allows every gated tool |
| `approval.default_policy` / `approval.tools.<tool>` | Hot | Per-tool approval policy; hooks re-read on each call. Machine writes (`channel_write`, `execute` and `execute_file` in write mode, `pyaml_measure`, `pyaml_apply`, `queue_add`, `queue_start`, and declared facility write tools) do not read it: the login's write switch position decides whether they ask |
| `control_system.type` | Cold | Requires MCP server restart. To change target for this session, use `control_target_set` (run-time switch, asks for approval) — do not rebuild to switch target |
| `control_system.target_switch.drain_timeout_s` | Cold | Read when a switch drains in-flight work, from the config the server cached at launch — requires MCP server restart |
| `control_system.target_switch.probe_timeout_s` | Cold | Read when a switch probes the new connection, from the config the server cached at launch — requires MCP server restart |
| `control_system.target_switch.probe_interval_s` | Cold | The target prober reads its interval once at server start — requires MCP server restart |
| `control_system.target_switch.live_gateway_acknowledged` | Cold | The operator's acknowledgment that the named live gateway is the real machine — requires MCP server restart before the live target is switchable |
| `control_system.connector.<target>.probe_channel` | Cold | Like every other `control_system.connector.*` key: read when the connector is built — requires MCP server restart |
| `archiver.*` | Cold | Requires MCP server restart |
| `.mcp.json` changes | Cold | Requires new Claude Code session |
| `.claude/settings.json` | Cold | Requires new Claude Code session |
| Hook scripts | Cold | Requires new Claude Code session |

Switching control target is not a config change: `control_system.type` only sets the target the agent starts on, and the `control_target_set` tool moves the current session between the machines this deployment has — `live` (the facility's own control system), `va` (the virtual accelerator) and `standin` (the live stand-in this deployment runs for itself) — at run time (it asks for approval first). `control_target` reports which of the three exist here and which is active. Never send an operator to `osprey build` to change target.

---
