# Finish moving app choices to `profile.yml`

Who sees an app is one `shown` line in the app's entry in `profile.yml`. A login
file no longer takes `apps:`, and `shown`, `panel_hidden` and `access` no longer
hold one answer for every login. The upgrade moved each app it could and left
the others unchanged in every file. Each line it printed names one place that is
left.

## Already done?

Nothing is left when no login file has an `apps:` key, and every `shown` is a
list and every `panel_hidden` and `access` a mapping in `profile.yml`, in the
overlays in `profiles/` and in the files they name in `extends:`.

## How to write the line

```yaml
apps:
  logbook-viewer:
    shown: [host, tier:readwrite, logbook]
    panel_hidden:
      host: true
    access:
      logbook: [user:carol]
```

A member is `host` for the host itself, `roster` for every person, `tier:<tier>`
for the people of one tier, `user:<name>` for one person, or the name of a login
listed in `modules.web_terminals.shared`. `shown: []` hides the app from
everyone.

Without a `shown` line, the host and every login file that does not say
`lists: own` see the app. Work out who saw it before you delete a login file's
entry: its `shown` won over the one in `profile.yml`, and its `access` list was
added to the one there.

## When `extends:` names another base

The upgrade moves no app while `extends:` names a file outside this repository,
because it does not read that file. It also moves none while an overlay in
`profiles/` has its own `extends:`, which takes the place of the one in
`profile.yml` and is named from the folder of `profile.yml`. Read the base
before you write a line:

- The logins its `modules.web_terminals.shared` lists count together with yours.
  A line names each by its own name, never as `tier:<login>`. The `demo` preset
  lists `logbook`, `knowledge` and `channel-finder`.
- A file's own `apps:` holds beneath yours, so an app it hides stays hidden from
  every login that does not show it. A preset passes on no `apps:`.

## When `exclude:` takes out a shared login

`exclude:` can take a login out of the list `modules.web_terminals.shared` that a
base or `profile.yml` states. The login is then a person's login, and an app's
line names it `tier:<login>`. The key must be spelled as in the file that states
the list: `modules.web_terminals.shared` takes nothing out of a `shared:` inside
`modules.web_terminals:`, which is how the `demo` preset spells it.

An exclusion in `profile.yml` holds with every overlay, also with one that lists
the login again. An exclusion in an overlay holds only where that overlay is
built, so there the login has another name than in `profile.yml`:

- `shown`: write the whole list in both files, with `logbook` in `profile.yml` and
  `tier:logbook` in the overlay.
- `panel_hidden` and `access`: the value `profile.yml` gives `logbook` also reaches
  the overlay, where the build refuses the name. Make the login the same in every
  build. Either move the exclusion to `profile.yml` and write `tier:logbook`
  everywhere, or delete it from the overlay and write `logbook` everywhere. As a
  shared login it is open to everyone on the roster.

## What to do

| What is left | What to do |
| --- | --- |
| `shown: true` or `shown: false` | List the members that see the app. |
| `panel_hidden: true` or an `access` list for every login | Give the value to each member it is for. |
| An app in a login file | Add the login's tier, or the shared login, to the app's line in `profile.yml`. Delete the entry from the login file. |
| An app in a login file that `profile.yml` does not list | List it in `profile.yml` if you want it. Delete the entry from the login file. |
| An `exclude:` that takes a login out in one overlay only | Name the login as that build does, as described above. |
| An `exclude:` the build refuses | Write `exclude: {config: {<key>: [<item>]}}`, with a key whose value is a list. |
| A `services` or `config` key in a login file's entry | Move it to the app's entry in `profile.yml`, where it holds for every login. |
| A file that is not valid YAML, or not UTF-8 text | Fix the file, then do the same in it. |
| A file in another repository, or behind a link | Make the same change there. |

An overlay in `profiles/` replaces the whole `shown` list of `profile.yml`, and
adds to its `panel_hidden` and `access`. An overlay that hides an app from one
tier therefore names everybody else, and one that shows a hidden panel says
`false` for that member.

## Check

Run `osprey upgrade` again. It prints nothing for this step once every place is
done.
