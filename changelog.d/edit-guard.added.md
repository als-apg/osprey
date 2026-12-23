A profile that lifts `Edit` with `claude_code.permissions.remove_deny` no
longer has to ship a hook of its own to pass the build. OSPREY wires its
`edit-guard` hook on `Edit` in that render, which refuses an edit to anything
Claude Code reads its configuration from (`.claude/`, `.mcp.json`,
`CLAUDE.md`), the rendered `config.yml`, the env files, the control-context
store and every path the python executor refuses executed code. It follows
symbolic links and `..`, ignores case, and refuses an edit it cannot place.
`Bash` gets no such guard: a path check on a shell would not hold.
