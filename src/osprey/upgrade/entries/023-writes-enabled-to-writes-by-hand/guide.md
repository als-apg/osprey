# Finish moving to `control_system.writes`

`control_system.writes` is a login's write ceiling: `never`, `asked` or
`allowed`. It replaces `control_system.writes_enabled` and every
`control_system.connector.<type>.writes_enabled`. The upgrade rewrote each
document it could decide and left the rest unchanged. Each line it printed names
one place that is left.

## What to do

| What is left | What to do |
| --- | --- |
| A retired key beside a `control_system.writes` that says something else | Set `control_system.writes` to the value you mean and delete the retired keys. |
| A connector block that holds only the retired key | Write `control_system.writes` once in the file. Delete the block, or give that machine the settings it needs. |
| A file that is not valid YAML | Fix the file, then replace the retired keys with one `control_system.writes`. |
| A retired key that comes from a YAML alias | Delete it where the alias is defined and write `control_system.writes` in the file. |
| A login that may be shared, because the file the line names is missing, unreadable or behind a link | Repair that file and run `osprey upgrade` again, which then gives the value. For a link, look in the file yourself: write `never` when `modules.web_terminals.shared` names the login there. |
| A comment about `writes_enabled` | Reword it for `control_system.writes`, or delete it. |
| A commented example of the old key, under a comment of your own | Delete the example. Reword the comment for `control_system.writes`, or delete it too. |
| A file in another repository, or behind a link | Make the same change there. |

For any other place the printed line gives the value the old keys amount to:
`allowed` when any of them was `true`, `never` otherwise. The new key covers
every machine, so `allowed` applies to machines whose own key was `false` too.
Write `never` if that is more than you want. A login named by
`modules.web_terminals.shared` in `profile.yml`, in a file of `profiles/` or in a
base of either is always `never`.

Run `osprey upgrade` again when the list is empty.
