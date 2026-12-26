# Move deployment settings out of the login files

Some `config:` keys hold for the whole deployment: the roster, the connectors,
the archiver, the timeouts of the target switch, paths and images. They are set
once, in `profile.yml`. A login file in `tiers/` may no longer set one, and the
build refuses it. Each line printed here names one such key.

## The question

**Should the login file's value hold for every login?** Until now it held for
one login only, so moving it to `profile.yml` changes the others.

## What to do

1. Compare the value with the one in `profile.yml`, or with the default when
   `profile.yml` does not set the key.
2. Settle it:

   | The login file's value | What to do |
   | --- | --- |
   | The same as the deployment's | Delete it from the login file. |
   | Right for every login | Move the line to `config:` in `profile.yml` and delete it from the login file. |
   | Meant for this login alone | It cannot be kept. Ask the facility which one value the deployment uses. |
   | Different in two login files | Ask the facility which one holds. |

3. When a key was nested, delete the mapping it leaves empty.

Ask the facility before you move one of these, because the new value reaches
every login:

- `control_system.target_switch.live_gateway_acknowledged`. It says somebody
  checked the gateway to the live machine. Never set it on your own.
- Anything below `control_system.connector`. It decides which machine the
  deployment talks to, and through which gateway.
- `claude_code.cli_version`. Every login runs the Claude Code version of the
  deployment's image, so a login cannot pin its own.
- `modules.web_terminals.users`. A list in `profile.yml` is replaced whole, not
  added to.

A login file may still set, among others, `control_system.writes`,
`control_system.target_switch.start`, `control_system.limits_checking`,
`simulation.models` and `claude_code.hooks`.

A file that is not valid YAML has to be repaired first. A file in another
repository, or behind a link, is changed where it lives.

Run `osprey upgrade` again when the list is empty.
