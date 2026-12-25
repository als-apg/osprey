**Breaking change:** OSPREY places the assistant's instruction text by what a
login enables — its tool servers and helpers — into `CLAUDE.md`, a helper's
prompt, or a skill the agent opens when a task calls for it, so the text every
session reads at start is shorter and a login is told only about what it can
use. The profile keys that selected that text are retired: `osprey build` and
`osprey validate` refuse `rules:`, `claude_md_template:` and an `exclude:`
entry `rules:`, and `osprey upgrade` deletes them (entry
`015-drop-instruction-keys`).

- Every file in `agent/rules/` is placed without being listed. One named like
  an OSPREY text replaces its wording under a `based_on` line naming the text
  it was taken from, and `osprey build` reports a copy whose OSPREY text has
  changed since. Any other name adds a text of the deployment's own, whose
  frontmatter may set `audience`, `read`, `description` and `logins`.
- A build's `.claude/rules/` is no longer read. `osprey upgrade` moves the rule
  files a build holds as yours to `agent/rules/`, adds `based_on` to copies of
  an OSPREY text, and copies a `CLAUDE.md` you had claimed to
  `var/agent_data/claude-md/` (entry `016-rule-files-to-agent-rules`). Two
  different texts of one name, and the text of that `CLAUDE.md`, are left to
  you (entry `026-rule-files-to-agent-rules-by-hand`).
- A person's own text, `agent/context/<name>/extra.md`, is built into that
  person's login, with or without a person file for them; a shared login cannot
  have one. `osprey upgrade` moves a text from `agent/context/<name>.md` there
  (entry `017-person-text-to-folder`).
- The assistant's `draft_setting_change` tool also drafts a change to an
  instruction text, which the admin answers under **Incoming change requests**.
  Unlike a setting change, it carries no mark, **Accept all** never takes it,
  and a safety text needs its name typed.

Upgrade entry: deployment/015-drop-instruction-keys, deployment/016-rule-files-to-agent-rules, deployment/017-person-text-to-folder, deployment/026-rule-files-to-agent-rules-by-hand
