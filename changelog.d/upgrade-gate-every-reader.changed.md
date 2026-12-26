Every command that reads a deployment's profile or facility tree now checks
the repository's format first, as `osprey build` already did. A repository
that needs `osprey upgrade` is refused with one message naming each entry
still to do and the `osprey upgrade` command to run; pending entries that are
only notices are printed and the command goes on. This covers `validate`,
`profile`, `facility`, `scaffold`, `app`, `users`, `set`, `up`, `restart`,
`web`, `init --force`/`--reset` and `watchdog replay`. `osprey upgrade` itself,
a first `osprey init`, `osprey web stop` and `osprey web sessions clear` are
not checked.
