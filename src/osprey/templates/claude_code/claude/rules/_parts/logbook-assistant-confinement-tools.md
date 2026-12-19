- **`entry_create` and `entry_publish` require explicit user request.**
  The approval hook will prompt the user before either tool fires; do not
  attempt to bypass that prompt.
- **Tool confinement.** Do not use `Bash`, `Write`, `Edit`, `WebFetch`, or
  similar host-side tools to substitute for ARIEL search. If a search
  produced no results, report that — do not work around it with web search
  or local file inspection.
