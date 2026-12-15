**Breaking change:** OSPREY places the assistant's instruction text by what a
login enables — its tool servers and helpers — into `CLAUDE.md`, a helper's
prompt, or a skill the agent opens when a task calls for it, so the text every
session reads at start is shorter and a login is told only about what it can
use. The profile keys that selected that text are retired: `osprey build` and
`osprey validate` refuse `rules:`, `claude_md_template:` and an `exclude:`
entry `rules:`, and `osprey init --revalidate` deletes them.

- Every file in `agent/rules/` is placed without being listed. One named like
  an OSPREY text replaces its wording under a `based_on` line naming the text
  it was taken from, and `osprey build` reports a copy whose OSPREY text has
  changed since. Any other name adds a text of the deployment's own, whose
  frontmatter may set `audience`, `read`, `description` and `logins`.
- A person's own text, `agent/context/<name>/extra.md`, is built into that
  person's login and needs a person file for them; a shared login cannot have
  one.
- The assistant's `draft_setting_change` tool also drafts a change to an
  instruction text, which the admin answers under **Incoming change requests**.
  Unlike a setting change, it carries no mark, **Accept all** never takes it,
  and a safety text needs its name typed. The settings page has no screen for
  the assistant's texts yet; it arrives in epic phase 7.
