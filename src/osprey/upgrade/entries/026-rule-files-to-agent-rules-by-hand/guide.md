# Finish moving your instruction texts to `agent/rules/`

The assistant reads your own instruction texts from `agent/rules/` only.
`CLAUDE.md` is composed by every build, and `.claude/rules/` in a build is no
longer read. The upgrade moved every rule file it could. Each line it printed
names one text that is left.

## What to do

| What is left | What to do |
| --- | --- |
| A rule file in a build, and different text in `agent/rules/` under the same name | Merge the two into the file in `agent/rules/`, then delete the one in the build. |
| A rule file in a build with nothing in `agent/rules/` | Move it to `agent/rules/`. |
| A `CLAUDE.md` you had claimed, in the build or kept in `var/agent_data/claude-md/` | Put what you still want into a file in `agent/rules/`, for example `agent/rules/our-notes.md`, then delete the copy the line names. |
| A file in `agent/rules/` named like an OSPREY text, with other frontmatter | Replace the frontmatter with the `based_on` line the printed line gives. To add a text of your own instead, rename the file. |
| A build whose `config.yml` cannot be read | Move the rule files you wrote to `agent/rules/`, then delete the build's `.claude/rules/`. |

Compare safety texts line by line: what `agent/rules/safety.md` says replaces
OSPREY's own safety text.

## Check

Run `osprey upgrade` again. It prints nothing for this step once every text is
in `agent/rules/`.
