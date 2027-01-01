---
name: deployment-shape
description: >
  Makes an anonymised copy of an OSPREY deployment repository for the OSPREY
  maintainers, so that a release can be tested against the shape of a real
  deployment before it ships: runs one script that keeps file names, configuration
  keys, nesting and OSPREY's own names and replaces every other value, then goes
  through the result with the person before anything is sent. Use when someone says
  "share my deployment's shape", "make the anonymised copy", "the maintainers asked
  for my configuration", "run the deployment-shape skill" or "help test osprey
  upgrade against our setup". To upgrade a repository, use `/osprey:upgrade`.
allowed-tools: Read, Glob, Grep, Bash
---

# Share a Deployment's Shape

You help a person make an anonymised copy of their deployment repository and decide
whether to send it. The script does the work. You run it, show what it wrote and
answer questions about it.

## The rules

- **Nothing leaves the machine through you.** You never upload, mail, push or paste
  the result anywhere. The person sends the archive themselves.
- **Change nothing in the repository.** The script only reads, and so do you.
- **Never open a secret file**: `.env` and its variants, `var/`, `build/`, key and
  certificate files. The script skips them; do not read them to "check".
- **Do not quote private values back.** When you compare the copy with the
  repository, name the file and the key, not the value.

## What the script does

`scripts/shape.py`, beside this file, reads the files git tracks and writes a
directory **outside** the repository:

| It keeps | It replaces | It leaves out |
| --- | --- | --- |
| File and directory names that are OSPREY's | Every other name, in paths too | The content of prose (rules, skills, knowledge pages, comments) |
| Configuration keys and their nesting | Names, user names, e-mail addresses | The content of code, except the lines importing OSPREY |
| List lengths, booleans, small numbers | Host names, addresses, ports, URLs | Secret files: listed by name, never opened |
| Values that are OSPREY's own words (`provider: anthropic`), and a release under a key ending in `version`, `release` or `tag` or in a package pin (`name==1.2.3`) | Paths, channel names, free text, large numbers | Anything git does not track |

Apart from releases and small numbers, a value is kept only when it is in
`scripts/vocabulary.txt.gz`, the list of words OSPREY itself ships. Everything else becomes a placeholder such as `x3fa9c1d2`.
The same original gives the same placeholder in every file, so a user name in the
roster still matches its folder, and a channel keeps its separators and a field
suffix such as `.VAL`. Placeholders are made with a key in
`~/.config/osprey/shape-key` that stays on the machine: a second run gives the
same placeholders, and nobody without the key can turn one back.

Lists and mappings of more than 200 entries are summarised: their length, how
many entries have each shape, and the first three. `--full` keeps them whole.

## Steps

1. **Where.** Go to the root of the deployment repository (the directory holding
   `profile.yml`). Run `git status --short` and say if files are untracked: the
   script will not see those.
2. **Run.** Use the Python OSPREY is installed in, since the script needs PyYAML:

   ```bash
   uv run python <path to this skill>/scripts/shape.py
   ```

   If `uv run` is not how this machine runs OSPREY, use the interpreter named in
   the first line of the `osprey` command (`head -1 "$(command -v osprey)"`).
3. **If it prints STOP**, a replaced value still stands in the output. Do not
   send anything. Tell the person, and ask them to report the message to the
   maintainers without the values in it.
4. **Go through the result together.** The script prints the directory it wrote.
   Show the person:
   - `MANIFEST.json`: every tracked file, its kind, and which were not read;
   - `shape/profile.yml` and one tier file, beside the originals;
   - a search of the directory for a few values they name themselves: a user
     name, a host name, a channel prefix, the facility's name. Report only
     whether each was found.
5. **What a kept word can give away.** A value that happens to be a word OSPREY
   ships stays readable, for example a host called `gateway`. Ask the person to
   skim `shape/` for anything they would not want read.
6. **Sending is theirs.** Say where the `.tar.gz` is and that the maintainers
   asked for it by mail. If they would rather not send it, the directory and the
   archive can simply be deleted; nothing else was changed.

## Questions people ask

- **Can it be public?** That is the person's choice; the default is that only the
  core maintainers see it.
- **Can I withdraw it?** Yes: ask the maintainers to delete it. Deleting
  `~/.config/osprey/shape-key` also makes sure no later copy lines up with it.
- **Why does it list my code files?** An upgrade has to know which of OSPREY's
  modules a deployment's own code imports. Only those import lines are kept.
