# Rename a skill that hides one of OSPREY's

OSPREY's rules send the agent to certain OSPREY skills by name. A skill of yours
with the same name would answer in their place, so the build refuses it. Each
line printed here names one entry under `skills:` that does this.

| OSPREY's skill | The rule that sends the agent to it |
| --- | --- |
| `artifacts` | `artifacts` |
| `control-system-connections` | `control-system-safety` |
| `diagnose` | `error-diagnosis` |
| `pyaml-tools` | `measurements` |
| `reported-events` | `helper-roster` |
| `test-ioc-safety` | `control-system-safety` |

## The question

**Does your skill still say something OSPREY's does not?** Compare
`agent/skills/<name>/SKILL.md` with OSPREY's text, which the installed package
holds in `osprey/templates/claude_code/claude/skills/<name>/`.

- **No, or it is an old copy.** Delete `agent/skills/<name>/` and its entry.
- **Yes.** Keep only what is yours, under a new name:
  1. Rename the folder to `agent/skills/<facility>-<name>/`.
  2. Set `name:` at the top of its `SKILL.md` to `<facility>-<name>`.
  3. Write its `description:` so the agent can tell when to use yours and when
     OSPREY's.
  4. Replace the entry with `skills/<facility>-<name>` in every file listed
     here.
  5. Search `agent/` for the old name and change the texts that meant yours.

Afterwards the agent has OSPREY's skill again. If the profile leaves it out,
list it under `skills:` by its bare name, for example `diagnose`.

A file that is not valid YAML has to be repaired first. A file in another
repository, or behind a link, is changed where it lives.

Run `osprey upgrade` again when the list is empty.
