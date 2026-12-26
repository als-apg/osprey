**Breaking change:** `osprey build` and `osprey validate` refuse the channel
directory's 2026.11.0 keys. `osprey upgrade` renames them: the section
`pv_directory` to `channel_directory`, its `display.ioc_health_suffixes` to
`display.server_health_suffixes`, and `claude_code.servers.pv-directory` to
`claude_code.servers.channel-directory`. It lists what it leaves to you.

Upgrade entry: deployment/020-channel-directory-keys, deployment/029-channel-directory-keys-by-hand
