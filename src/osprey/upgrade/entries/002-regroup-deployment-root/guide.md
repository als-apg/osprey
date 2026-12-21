# Regroup the deployment root

This entry brings a deployment to deployment format 2. The deployment root's
sources are regrouped under `agent/`, `ops/`, `facility/` and `web/`, the
`data/` directory and the `data:` profile key are retired, and the
channel-finder benchmark queries get their own folder. Every command that reads
the deployment root, `osprey set` included, refuses a root still laid out the
old way.

## Already done?

A deployment already in the regrouped layout has nothing left to do: if none
of the old paths below exists, there is no `data/` directory and no profile
document holds a `data:` line, the deployment is at format 2. Deployments made
by `osprey init`, or revalidated, on recent OSPREY may read as an older format
and still need no change.

## What moved

Paths are relative to the deployment root.

| Old path | New path |
| --- | --- |
| `rules/`, `skills/`, `agents/`, `commands/`, `output-styles/`, `hooks/` | `agent/<same>/` |
| `web-terminal-context/` | `agent/context/` |
| `watchdogs/` | `agent/watchdogs/` |
| `data/code_review/` | `agent/code_review/` |
| `mcp_servers/` | `agent/mcp_servers/` |
| `services/`, `project/`, `scripts/` | `ops/<same>/` |
| `osprey.service` | `ops/osprey.service` |
| `ci-extra.yml` | `ops/ci-extra.yml` |
| `data/facility/` | `facility/` |
| `data/facility/benchmarks/cross_paradigm/queries/` | `facility/benchmarks/channel_finder/` |
| `data/landing/` | `web/landing/` |
| `data/canopy/` (`library/`, `collections/`, `theme/`) | `web/canopy/` |
| `data/.runtime/` and `data/<lane>_curve/` | `var/runtime/` and `var/runtime/<lane>_curve/` (not tracked) |

The benchmark queries (`in_context_queries.json`, `tree_queries.json`) move
whether the facility tree sits at `data/facility/` or already at `facility/`.
The `data:` line is deleted from every profile document. Profile keys and list
prefixes such as `rules/safety` name a row and do not change. The canopy
payload and wheels are no longer staged at the root: `osprey build` writes
them under `build/`, and the copies left at the root are deleted.

`example/before/` and `example/after/` show the smallest tree before and after.

## How to finish

1. Upgrade OSPREY in every deployment first. The refusal and `--revalidate`
   come with the new OSPREY, and an older OSPREY does not read the new layout.
   A deployment that mounts a machine repository also follows the facility
   format-2 entry's order for that repository.
2. Run `osprey init --revalidate <repo>` with the new OSPREY. It moves the
   files, rewrites the profile values that name a moved path (keeping a `./`
   prefix), edits the moved paths in `.gitlab-ci.yml` and `.dockerignore`, and
   deletes the `data:` line. Instead, you may run any command that reads the
   root and paste the block it prints, which ends with
   `osprey init --revalidate <repo>` when nothing listed needs you first. A
   second run changes nothing.
3. Deal with what is left for you; each item keeps the repo refused until it
   is resolved:
   - anything else still in `data/`, listed by name (content the render must
     see goes under `facility/`); only the unmodified `data/README.md` OSPREY
     shipped is deleted for you
   - a file present at both its old and its new path: keep one, delete the
     other
   - a `data:` value that is not deleted (a path outside the repository,
     different values in different profile documents): move what it held by
     hand, then delete the line
4. Check by hand, since paths inside these are not rewritten:
   `ops/ci-extra.yml`, each `ops/services/<name>/Dockerfile`, the scripts in
   `ops/scripts/`, shell commands in the profile's `lifecycle` `run` values,
   absolute and `{project_root}/` profile values, and any `.gitlab-ci.yml`
   line listed with its line number for holding the bare name
   `osprey.service` or `ci-extra.yml`. Tooling that spells image paths as
   `/app/<project>/data/...` now spells them `/app/<project>/facility/...` or
   `/app/<project>/web/...`; paths under `build/data/` do not change.
5. Host steps: run `osprey build`. If the generated `osprey.service` moved,
   copy `ops/osprey.service` to `~/.config/systemd/user/`, then run
   `systemctl --user daemon-reload` and
   `systemctl --user enable --now osprey.service`. If the generated boot hook
   moved, edit the crontab with `crontab -e` and replace the
   `osprey-boot-hook` lines with the ones printed. Commit.
