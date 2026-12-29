# Changelog fragments

Changelog entries live here, one small file per change, instead of being written
straight into `CHANGELOG.md`. Two pull requests that both edit `CHANGELOG.md`
collide on the same lines; two pull requests that each add their own file here
never do.

## Adding one

Create a file named `changelog.d/<name>.<type>.md`:

- **`<name>`** — the issue number when there is one (`745.changed.md`,
  `745-gate.fixed.md`). A leading number *is* the issue number: it becomes a
  `(#745)` reference at the end of the entry, so never start a name with a date
  or any other number that is not an issue number — and do not repeat the
  number in the text; a trailing `(#745)` fails the check. With no issue, use a
  short slug (`gate.fixed.md`); no reference is added, and writing one yourself
  at the end of the text (`(#735, #737)`) is fine.
- **`<type>`** — one of:

  | Type | File | Use it for |
  | --- | --- | --- |
  | added | `745.added.md` | New capability |
  | changed | `745.changed.md` | Different behaviour of something that existed |
  | deprecated | `745.deprecated.md` | Still works, will go away |
  | removed | `745.removed.md` | Gone |
  | fixed | `745.fixed.md` | Bug fix |
  | security | `745.security.md` | Security fix |
  | internal | `745.internal.md` | Work users never see — satisfies the check, renders nothing |

The body is the changelog bullet's text *without* the leading `- `: one or two
sentences in present tense, written for someone using OSPREY, wrapped at about
78 columns. A bold opener (`**Breaking change:** …`) is fine. Do not start the
file with a list marker, a heading, or a code fence — sub-bullets and fenced
blocks further down are fine.

```
Web terminal writes from a proxied panel no longer fail with `HTTP 403`. The
proxy now drops the browser's `Origin` header on the hop to the panel's
sidecar, as it already did for the operator's credentials.
```

## A breaking change

A fragment is breaking when a deployment, a facility tree or code that worked
with the last release no longer does, or does something else because a default
or a meaning changed. It starts with `**Breaking change:**`, and its last
paragraph is one line that names the upgrade entries for the break:

```
Upgrade entry: deployment/012-live-standin-to-standin, deployment/024-live-standin-to-standin-by-hand
```

An entry is `<row>/<folder>`, by its full folder name. `deployment` entries are
the folders of `src/osprey/upgrade/entries/`, and `facility` entries those of
`packages/osprey-facility/src/osprey_facility/entries/`. A fragment may name
entries of both. Name every entry that carries part of the break, the guided one
beside the automatic one.

An HTML comment may follow at the end of the line, such as the
`<!-- retired-spelling -->` that lets a folder name spell a retired word.

When the upgrade has nothing to change or to say, the line gives the reason
instead, as in `Upgrade entry: none (Python API only)`. The reason is one of:

| Reason | Use it when |
| --- | --- |
| `Python API only` | Only Python code that imports the name is affected |
| `written by the build` | `osprey build` writes the file or value again |
| `runtime behaviour` | A running program does or reports something else, no file states it, and nobody has anything to do or to check. If a facility has, write a `notice` entry and name it instead |
| `example data` | Only the content of the example facility changed |
| `command removed` | A command is gone or has a new name |

Keep the line when the release notes are edited: it stays with the entry in
`CHANGELOG.md`.

## The check

A pull request that touches `src/`, `packages/` or `plugins/` needs a fragment;
the check below names those directories in every verdict. The exceptions are
`packages/osprey-connectors/` and `packages/osprey-facility/`, which release on
their own `osprey-connectors-v*` and `osprey-facility-v*` tags and keep their
own changelogs: a change to what ships in one of their wheels needs a fragment in
that package's `changelog.d/` instead (see the README there).

A dependency update needs no fragment. The release writes one entry for all of
them (`scripts/dependency_changes.py`), from what the previous release tag
carried: the Python packages `pyproject.toml` requires at their `uv.lock`
versions, and the `osprey app check` toolchain in
`src/osprey/apps/js_check/package.json`. So a pull request that changes only
that manifest and its lockfile passes the check without one.

To check before pushing:

```bash
uv run python scripts/changelog_fragments.py check --base origin/main
```

`uv run python scripts/check.py quick --changed origin/main` runs the same check
(add `--worktree` to count uncommitted fragments), and the `lint` CI job enforces it.

## Hands off CHANGELOG.md

The `[Unreleased]` section of `CHANGELOG.md` is written only by the release
fold, which turns every fragment here into a bullet and deletes the file. Adding
a bullet by hand fails the check, and so does deleting a fragment before the
fold — unless a commit in the same pull request supersedes it, for instance by
removing the component it describes, and names it in its message with one
`Retires-fragment: <file name>` trailer per fragment. Changing a fragment's type is a rename, not a deletion: keep the name,
swap the type in the filename, and the check reports it as a retype. To correct
an entry that is already in `CHANGELOG.md`, open a pull request that changes
nothing but that file.

This README is the only permanent file in this directory.
