# Finish the move to `tier` in the roster and the login files

A login tier is called `tier` in the roster, and each tier is one login file,
`tiers/<name>.yml`. The automatic step `roster-keys-to-tier` rewrote what left
no question. Each line listed here needs your decision: it still uses the old
spelling, or it states a key a login file in `tiers/` may not hold.

| Old, under `modules.web_terminals` | New |
| --- | --- |
| `default_persona` | `default_tier` |
| `users[].persona` | `users[].tier` |
| `authorization.roles.<role>.persona` | `authorization.roles.<role>.tier` |
| `personas.<name>` | the file `tiers/<name>.yml` |

## A key is spelled both ways

```yaml
users:
  - name: alice
    persona: readonly
    tier: readwrite
```

The two disagree. Decide which tier is meant, write it under `tier`, and delete
the old key. The tier decides what the person may do, so ask if you are not
sure.

## The key arrives through a YAML merge

```yaml
x-reader: &reader
  persona: readonly
config:
  modules.web_terminals:
    users:
      - <<: *reader
        name: alice
```

The listed line is the one in the shared block. Rename the key there when only
the roster uses the block. If something else merges it too, write `tier` at each
user or role instead, and take the old key out of the block. When a user states
its own `tier` as well, that is a key spelled both ways: decide as above.

## A field of the `personas` catalog

OSPREY 2026.11 already ignored the catalog. Settle each field, then delete it.
When nothing is left in the catalog, delete the `personas` key.

- **`extra_mounts`, `seed_base`, `image`.** If the login should have it, set it
  at the top level of `tiers/<name>.yml`, beside `name:`. If that file already
  states another value, that value is the one in force today; keep it unless you
  want the change. `seed_base: false` keeps the shared base text out of that
  login; any other value changes nothing. A setting in a variant or in an `extends:` base applied to
  that variant or base only, while `tiers/<name>.yml` serves every variant.
- **`landing_group`.** To give cards their own heading on the landing page, add
  a section under `modules.web_terminals.landing.groups`.
- **`build_profile` names another file.** The catalog built `<name>` from a file
  of another name; now a tier takes its name from its file. Either rename the
  file to `tiers/<name>.yml`, or set `tier` of each user and role that says
  `<name>` to the file's own name, and `default_tier` too. Put the entry's other
  settings into that same file.
- **Any other field.** Nothing reads it. Delete it.

## A login file says how the login is attached

```yaml
# tiers/readonly.yml
deploy_services: false
services: {}
config:
  modules.web_terminals.enabled: false
```

The build sets these three for every login and refuses a login file that
repeats them. Delete the lines, and any mapping they leave empty. The login
stays as it was.

Do not move them to `profile.yml`. There they would switch the services or the
web terminals off for everyone.

## A login file states `exclude`

```yaml
# tiers/readonly.yml
exclude:
  skills: [build-interview]
```

A login adds to the lists of the deployment and cannot take anything away from
them. If you only delete `exclude`, the login gets the entries back. Choose
another way to keep them out first, then delete it.

- **Give the login its own lists.** Write `lists: own` in the login file. Its
  `hooks`, `skills`, `agents`, `output_styles` and `web_panels` then come from
  this file alone, so list everything the login should have, without the
  excluded entries:

  ```yaml
  name: Read-only
  lists: own
  skills: [session-report]
  web_panels: [ariel]
  ```

  State `name`, `default_panel` and `channel_finder_mode` here too; they are no
  longer taken from `profile.yml`. Nor is any `claude_code.servers` setting: switch
  off each server the login should not have, with
  `claude_code.servers.<name>.enabled: false` under `config:`.
- **Take the entries out of the deployment.** Delete them from the list in
  `profile.yml`. When they come from its `extends:` base, move the `exclude`
  block to `profile.yml` instead. Then add them, by name, to each login file
  that should keep them. This is the way for an entry under `exclude.config` or
  `exclude.dependencies`, which `lists: own` does not reach.

Leave a hook that guards tool calls, such as `approval` or `writes-check`, in
`profile.yml`. The deployment's guards now hold for every login, so an `exclude`
of one is only deleted.

## The file is a link or lies in another repository

Make the change where the file lives, commit it there, and update the link or
submodule here.

## The file is not valid YAML

Repair it first, then make the changes above in it.

Run `osprey upgrade` again when the list is empty.
