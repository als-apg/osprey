**Breaking change:** A web-terminal login's published starting password is
declared as `password:` on its entry under `modules.web_terminals.users`, and
the `demo` preset's logins carry theirs there instead of as
`env.defaults.OSPREY_AUTH_PW_<USER>`. A deployment that replaces the roster
therefore takes none of the preset's passwords with it, `osprey init` writes
none into `.env` (the demo still gets the file, holding only its header), and
neither a rendered `config.yml` nor the profile copy an image is built from
carries the key. An existing login keeps its password: a stored hash still
wins, then `OSPREY_AUTH_PW_<USER>` in `.env`, then the roster entry.
`osprey build` and `osprey validate` now refuse a profile that declares
`env.defaults.OSPREY_AUTH_PW_<USER>`; `osprey upgrade` lists each one for you
to move to the roster or drop (deployment entry
`034-published-password-defaults`). `osprey up` refuses, on an origin other
machines reach, a login whose password is its own username as well as one that
accepts its published password.

Upgrade entry: deployment/034-published-password-defaults
