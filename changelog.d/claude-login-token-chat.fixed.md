`osprey chat` and the web terminal no longer start signed out on a host that
signs in to a Claude subscription with `CLAUDE_CODE_OAUTH_TOKEN`. The token
reaches the agent only when the configured provider launches on a Claude login,
holds no key and talks to Anthropic's own host; any other launch, and a terminal
on its user's own login, drops it.
