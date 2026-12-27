# Say who gets the raw terminal

`web.terminal: true` gives a login the raw terminal, a shell beside the agent.
The build now refuses it on three logins:

- one whose card others than its own user may open (`access:`), when people sign
  in to the web terminals;
- the `default_tier`, when `profile.yml` leaves the terminal off;
- the one in `dispatch.tier`, whose runs have nobody watching.

Each line of the list names the file that turns the terminal on, and the login.

**Who needs the raw terminal?**

- **Nobody.** Delete the key from the file.

- **The administrators.** Delete the key from the file and write it in their
  login file, such as `tiers/admin.yml`:

  ```yaml
  config:
    web.terminal: true
  ```

- **Every login but the one the line names.** Leave the key in `profile.yml`,
  and turn it off in the login file, `tiers/<login>.yml`:

  ```yaml
  config:
    web.terminal: false
  ```

## When the line names the `hello-world` preset

The preset now turns the terminal on, so there is no key to delete. Write
`web.terminal: false` under `config:` in `profile.yml`, spelled with the dot. If
the line is about the dispatch workers, write `web.config_panel.enabled: false`
too, unless the profile already does: the build refuses both on their login.

## When it is not that simple

- **The value is empty, `null` or another word.** For a card others may open and
  for the `default_tier` the build counts it as on. Write `true` or `false`.
- **A file cannot be read.** Repair it first.
- **The file is a link or lies in another repository.** Change it where it
  lives, commit it there, and update the link or submodule here.

Run `osprey upgrade` again when the list is empty.
