The settings page's **Notes** is a login's notebook: each note shows its
text, its date and who wrote it, and is added, edited or deleted in place; no
file name or path is shown. A shared login has one notebook for everyone
signed in to it. The assistant no longer saves a note without asking: the
`memory-guard` hook shows the person the notes a write would add, change or
remove, and records an approved note as the assistant's. Where nobody can
answer, such as a dispatch run or a session outside the `default`, `auto`,
`acceptEdits` and `plan` modes, the write is refused. A render with `Bash`
reachable can still write the notebook without asking.
