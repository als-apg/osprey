**Breaking change:** `osprey build` and `osprey validate` refuse the profile
keys `rules:` and `claude_md_template:` and an `exclude:` entry `rules:`, and a
build's `.claude/rules/` is no longer read. OSPREY places its own instruction
texts by what a login enables, and every file in `agent/rules/` without a list.
A person's own text is `agent/context/<user>/extra.md`. `osprey upgrade` deletes
the keys, moves your texts, and lists what it leaves to you. The assistant's
`draft_setting_change` tool also drafts changes to instruction, helper and skill
texts.

Upgrade entry: deployment/015-drop-instruction-keys, deployment/016-rule-files-to-agent-rules, deployment/017-person-text-to-folder, deployment/026-rule-files-to-agent-rules-by-hand, deployment/027-person-text-to-folder-by-hand
