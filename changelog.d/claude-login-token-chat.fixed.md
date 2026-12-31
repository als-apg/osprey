`osprey chat` and the web terminal no longer start signed out on a host that
signs in to a Claude subscription with `CLAUDE_CODE_OAUTH_TOKEN`. The token was
dropped from the agent's environment together with Claude Code's session
variables.
