Every command that reads a deployment's profile or facility tree now checks
the repository's format first, as `osprey build` already did. A repository
that needs `osprey upgrade` is refused with one message naming each entry
still to do and the `osprey upgrade` command to run; pending entries that are
only notices are printed and the command goes on. This covers `validate`,
`profile`, `facility`, `scaffold`, `app`, `users`, `set`, `up`, `restart`,
`init --force`/`--reset` and `watchdog replay`. `osprey upgrade` itself and a
first `osprey init` are not checked.
