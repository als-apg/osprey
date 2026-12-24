# Finish the move to `tier` in the roster

A login tier is called `tier` in the roster, and each tier is one login file,
`tiers/<name>.yml`. The automatic step `roster-keys-to-tier` rewrote what left
no question. Each line listed here still uses the old spelling and needs your
decision.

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

## The file is a link or lies in another repository

Make the change where the file lives, commit it there, and update the link or
submodule here.

## The file is not valid YAML

Repair it first, then make the changes above in it.

Run `osprey upgrade` again when the list is empty.
