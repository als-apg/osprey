# Move login passwords out of `env.defaults`

The `demo` preset used to publish its logins' passwords in `profile.yml`, as
`env.defaults.OSPREY_AUTH_PW_<USER>`. `osprey init` copied them to `.env`. A
password is no longer an env default, and the build refuses one.

`<USER>` is the login's name in capitals, with `-` written as `_`:
`OSPREY_AUTH_PW_ALICE_B` belongs to `alice-b`.

## The question

**Is this password meant to be public?** Everybody who can read the repository
can read it. Do not repeat a password in your answer, a commit message or a log.

| The password | What to do |
| --- | --- |
| Public on purpose, such as a demo's `alice` | Write it as `password:` on the login's entry in the roster. |
| Meant to be private | It is not private any more. Do not move it. The login needs a new one, see below. |
| For a login that is not in the roster | Drop it. |

A public password goes on the roster:

```yaml
config:
  modules.web_terminals:
    users:
      - name: alice
        index: 0
        password: alice
```

The value is a string, so quote a password of digits. Then delete the default
from `env.defaults`, and delete `defaults:` or `env:` when nothing is left in
it.

## A login that needs a new password

Deleting the default does not change a password in use. A login keeps the
stored one, or the `OSPREY_AUTH_PW_<USER>` line in `.env`, which wins over the
roster. For a login whose password was meant to be private, ask the facility
to run this on the host of the deployment:

```bash
osprey users passwd <user>
```

It asks for the new password, so a person types it. The old one stays in the
repository's history.

A file that is not valid YAML has to be repaired first. A file in another
repository, or behind a link, is changed where it lives.

Run `osprey upgrade` again when the list is empty.
