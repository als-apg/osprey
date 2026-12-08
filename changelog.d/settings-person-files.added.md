A person on a multi-user deployment's roster can have settings of their own
in `users/<name>.yml`, beside `tiers/`. `osprey build` lays the file over that
person's access level and renders them into their own project and image; a
person without a file keeps sharing their access level's render. A person
file sets per-action approval choices (`approval.tools.<tool>: always` or
`skip`) and turns on skills the access level lacks. Anything else it spells
is refused by `osprey build` and `osprey validate` with the same message,
naming the file, the line and the fix, as is a file for nobody on the roster,
for a shared login or a card others may open, or for a person whose access
level single sign-on decides. `osprey validate users/<name>.yml` checks one
file, `osprey users list` marks who has one, `osprey users remove` deletes
it, and `osprey init --force` and `--reset` leave `users/` alone. These keys
are now set per login, so a person file may set them:

- `approval.tools.add_panel_to_rail`
- `approval.tools.archiver_read`
- `approval.tools.channel_read`
- `approval.tools.entry_create`
- `approval.tools.entry_publish`
- `approval.tools.register_panel`
- `approval.tools.remove_panel_from_rail`
