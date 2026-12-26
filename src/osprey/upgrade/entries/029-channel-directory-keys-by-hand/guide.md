# Finish the channel directory's key names

The build no longer reads the channel directory's old keys. The step
`channel-directory-keys` renamed every one it could.

| Old key under `config:` | New key |
|---|---|
| `pv_directory` | `channel_directory` |
| `display.ioc_health_suffixes` in that section | `display.server_health_suffixes` |
| `claude_code.servers.pv-directory` | `claude_code.servers.channel-directory` |

## What to do

Each line of the list names one file and one key in it:

- **The file states the old and the new key.** Compare the two values, keep what
  the deployment should use under the new key, and delete the old key. The
  releases that read `pv_directory` ignored `channel_directory`, so on such a
  release the old key is the one that was in effect.
- **The file cannot be read.** Repair it, then rename the key in it.
- **The file is a link.** Rename the key in the file the link leads to.
- **The file belongs to another repository.** Rename the key there and update
  this repository's copy, a submodule for example.

Run `osprey upgrade` again when the list is empty.
