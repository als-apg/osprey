# Finish moving your instruction texts to `agent/rules/`

The assistant reads your own instruction texts from `agent/rules/` only.
`CLAUDE.md` is composed by every build, and `.claude/rules/` in a build is no
longer read. The upgrade moved every rule file it could. Each line it printed
names one file that is left.

## What to do

| What is left | What to do |
| --- | --- |
| A rule file in a build, and different text in `agent/rules/` under the same name | Merge the two into the file in `agent/rules/`, then delete the one in the build. |
| A rule file in a build with nothing in `agent/rules/` | Move it to `agent/rules/`. |
| A Markdown file in a subdirectory of `agent/rules/` | Move it directly into `agent/rules/`, under a name no file there has. If the assistant should not read it, move it out of `agent/rules/`. |
| A file in `agent/rules/` that is not Markdown, such as a table or a picture | Move it out of `agent/rules/`, to a folder outside `agent/`. If the assistant should read its text, put that text into one Markdown file directly in `agent/rules/` and delete the original. |
| The same two kinds of file in a build | Do the same with the file in the build; the next build does not keep it. |
| A `CLAUDE.md` you had claimed, in the build or kept in `var/agent_data/claude-md/` | Put what you still want into a file in `agent/rules/`, for example `agent/rules/our-notes.md`, then delete the copy the line names. |
| A file whose name the build refuses | Rename it to lower-case words joined by hyphens, for example `beam-operations.md`. |
| A file with a name OSPREY keeps for something else | A person's own text goes to `agent/context/<person>/extra.md`, the text every web-terminal login reads to `agent/context/base.md`. Otherwise rename the file. |
| A file in `agent/rules/` named like an OSPREY text, with other frontmatter | Do what the printed line says: put the `based_on` line it gives in place of the frontmatter, or remove the keys it names. To add a text of your own instead, rename the file. |
| Any other file with frontmatter the build refuses | Remove or correct the keys the line names. `paths` has no replacement: the assistant reads the text at the start of every session, or only when a task needs it with `audience: main` and `read: on-demand`. |
| A file with no text | Write the text, or delete the file. |
| A file with `{{`, `{%` or `{#` in its text | Replace the mark with plain text; nothing fills in a template there. |
| A file that cannot be read | Save it as UTF-8 text. |
| A build whose `config.yml` cannot be read | Move the rule files you wrote to `agent/rules/`, then delete the build's `.claude/rules/`. |

A file named like an OSPREY text replaces that text, so give your own rule
another name.

Compare safety texts line by line: what `agent/rules/safety.md` says replaces
OSPREY's own safety text.

Run `osprey upgrade` again when the list is empty.
