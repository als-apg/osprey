**Breaking change:** `osprey build` and `osprey validate` refuse a deployment
skill that replaces a library skill an always-read rule sends the agent to
(such as `skills/diagnose`); rename it, e.g. to `skills/<facility>-diagnose`.
`osprey upgrade` lists each one (entry `033-rule-required-skill-rename`).

Upgrade entry: deployment/033-rule-required-skill-rename
