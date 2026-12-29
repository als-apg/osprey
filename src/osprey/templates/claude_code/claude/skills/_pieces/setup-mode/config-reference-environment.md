### Required Environment Variables

| Variable | Purpose | Required |
|----------|---------|----------|
| `OSPREY_CONFIG` | Path to config.yml | Recommended (falls back to `./config.yml`) |
| `OSPREY_SESSION_ID` | Session isolation for workspace | Optional |
| `CLAUDE_PROJECT_DIR` | Claude Code project directory | Set by Claude Code |

### Workspace Structure

Expected subdirectories in `{agent_data_root}/`:
- `data/` — Data context entries
- `plots/` — Generated static/interactive plots
- `memory/` — Persistent memory store
- `artifacts/` — Saved artifacts (HTML reports, dashboards)
- `screenshots/` — Screen captures
- `results/` — Channel read results

---
