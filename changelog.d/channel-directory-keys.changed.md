**Breaking change:** `osprey upgrade` renames the channel directory's keys in a
profile written for 2026.11.0: the section `pv_directory` to
`channel_directory`, its `display.ioc_health_suffixes` to
`display.server_health_suffixes`, and `claude_code.servers.pv-directory` to
`claude_code.servers.channel-directory` (deployment entry
`020-channel-directory-keys`). It lists a file that states a key under both
names, and a profile file it may not change, for you to finish by hand
(`029-channel-directory-keys-by-hand`).

Upgrade entry: deployment/020-channel-directory-keys, deployment/029-channel-directory-keys-by-hand
