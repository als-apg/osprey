# Finish moving to `control_system.writes`

`control_system.writes` is a login's write ceiling: `never`, `asked` or
`allowed`. It replaces `control_system.writes_enabled` and every
`control_system.connector.<type>.writes_enabled`. The upgrade rewrote each
document it could decide and left the rest unchanged. Each line it printed names
one place that is left.

## Already done?

Nothing is left when `profile.yml`, the files in `tiers/` and `profiles/`, and
the files they name in `extends:` hold no retired key and no comment that names
`writes_enabled`.

## What to do

| What is left | What to do |
| --- | --- |
| A retired key beside a `control_system.writes` that says something else | Set `control_system.writes` to the value you mean and delete the retired keys. |
| A connector block that holds only the retired key | Write `control_system.writes` once in the file. Delete the block, or give that machine the settings it needs. |
| A file that is not valid YAML | Fix the file, then replace the retired keys with one `control_system.writes`. |
| A retired key that comes from a YAML alias | Delete it where the alias is defined and write `control_system.writes` in the file. |
| A comment about `writes_enabled` | Reword it for `control_system.writes`, or delete it. |
| A commented example of the old key, under a comment of your own | Delete the example. Reword the comment for `control_system.writes`, or delete it too. |
| A file in another repository, or behind a link | Make the same change there. |

The printed line gives the value the old keys amount to: `allowed` when any of
them was `true`, `never` otherwise. The new key covers every machine, so
`allowed` applies to machines whose own key was `false` too. Write `never` if
that is more than you want. A login named by `modules.web_terminals.shared` is
always `never`.

## Check

Run `osprey upgrade` again. It prints nothing for this step once every place is
done.
