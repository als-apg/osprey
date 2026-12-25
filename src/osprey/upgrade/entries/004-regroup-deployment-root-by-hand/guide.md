# Finish regrouping the deployment root

The step before this one, `regroup-deployment-root`, moved the root's sources
under `agent/`, `ops/`, `facility/` and `web/`. It never overwrites a file and
never moves another git repository, so what it could not decide is listed below
for you. The next entries read the new paths only, so finish this list first.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## Where each path goes

Paths are relative to the deployment root.

| Old path | New path |
| --- | --- |
| `rules/`, `skills/`, `agents/`, `commands/`, `output-styles/`, `hooks/` | `agent/<same>/` |
| `web-terminal-context/` | `agent/context/` |
| `watchdogs/`, `mcp_servers/` | `agent/<same>/` |
| `data/code_review/` | `agent/code_review/` |
| `services/`, `project/`, `scripts/` | `ops/<same>/` |
| `osprey.service`, `ci-extra.yml` | `ops/<same>` |
| `data/facility/` | `facility/` |
| `data/landing/` | `web/landing/` |
| `data/canopy/` (`library/`, `collections/`, `theme/`) | `web/canopy/` |
| `data/.runtime/`, `data/<lane>_curve/` | `var/runtime/`, `var/runtime/<lane>_curve/` (not tracked) |

When `data:` named another directory of this repository, `facility/`,
`canopy/` and `landing/` inside that directory move the same way.

## How to finish

1. A path that **both exist** says of: compare the two files, put what you want
   to keep at the new path, and delete the old one. Certificates under
   `data/.runtime/` or `data/<lane>_curve/` move together or not at all, so
   keep one whole set, never files of both.
2. A path that is or holds **another git repository**: move it with
   `git mv <old> <new>` when it is a submodule, else with `mv`.
3. What `data/` **still holds**: content the build must see goes under
   `facility/`, everything else anywhere outside `data/`. Then delete `data/`.
4. A **`data:` line**: once what the build read from that directory has moved,
   delete the line. Where `data` is **a link**, the step moved nothing out of it:
   copy or move what the build read there to the new paths in the table, then
   delete the line and the link. Copy when another deployment reads the same
   directory.
5. An **`extends:` base, `machine:` tree, value, command or pattern naming an old
   path**: change it as listed. The later `lifecycle` phases run in the rendered
   tree, whose paths did not change, so only `pre_build` steps are listed.
6. Run `osprey upgrade` again.

Read these yourself, since nothing looks inside them: `ops/ci-extra.yml`, each
`ops/services/<name>/Dockerfile` and the scripts in `ops/scripts/`. Tooling
that spells image paths as `/app/<project>/data/...` now spells them
`/app/<project>/facility/...` or `/app/<project>/web/...`.
