**Breaking change:** the deployment root's sources are regrouped under
`agent/` and `ops/`, and a root still laid out the old way is refused. Sources
move:

- `rules/`, `skills/`, `agents/`, `commands/`, `output-styles/` and `hooks/` to
  `agent/<same>/`
- `web-terminal-context/` to `agent/context/`
- `watchdogs/` to `agent/watchdogs/`
- `data/code_review/` to `agent/code_review/`
- `mcp_servers/` to `agent/mcp_servers/`
- `services/`, `project/` and `scripts/` to `ops/<same>/`
- `osprey.service` to `ops/osprey.service`, and `ci-extra.yml` to
  `ops/ci-extra.yml`
- `data/.runtime/` to `var/runtime/`

Profile keys and list prefixes such as `rules/safety` or `skills/orbit-check`
name a row and do not change. The canopy payload and the two canopy wheels are
no longer staged at the repo root: `osprey build` writes them to
`build/canopy_payload/` and `build/*.whl`, and the migration deletes the
copies left at the root.

Every command that reads the deployment root now stops before reading anything
while `osprey upgrade` has work to do on it, and names that command. Run it to
migrate:

- `002-regroup-deployment-root` moves the sources, merging into a directory
  that already exists file by file, and rewrites the path values, `extends:`
  bases and `machine:` trees of the profile and the patterns of `.dockerignore`
  that name a moved path.
- `003-regroup-host-steps` names what to do on the host, and the files to read
  yourself because the paths inside them are not rewritten.
- `004-regroup-deployment-root-by-hand` lists what is left for you: a file
  present at both its old and its new path, a path that is or holds another git
  repository, and every value, `extends:` base, `machine:` tree, `pre_build`
  command or pattern still naming an old path. The run stops there until the
  list is empty.
- `030-regroup-pipeline-and-foreign-data` lists each `.gitlab-ci.yml` line that
  names an old path. No command of `osprey upgrade` writes that file.

Upgrade OSPREY in every deployment first, then migrate each one: an older
OSPREY does not read the new layout. A deployment that mounts a machine
repository follows the machine-repository upgrade order described with the
facility tree change.

Host steps, once the files have moved: run `osprey build`. If the generated
`osprey.service` moved, copy `ops/osprey.service` to
`~/.config/systemd/user/`, then `systemctl --user daemon-reload` and
`systemctl --user enable --now osprey.service`. If the generated boot hook
moved, edit the crontab with `crontab -e` and point the `osprey-boot-hook`
lines at `ops/scripts/`; a crontab that still names the old path does not start
the deployment after a reboot.

Check by hand; the paths inside these files are not rewritten:
`ops/ci-extra.yml`, each `ops/services/<name>/Dockerfile`, the operator
scripts in `ops/scripts/`, and any shell command in the profile's
`lifecycle` `run` values.

Upgrade entry: deployment/002-regroup-deployment-root, deployment/003-regroup-host-steps, deployment/004-regroup-deployment-root-by-hand, deployment/030-regroup-pipeline-and-foreign-data
