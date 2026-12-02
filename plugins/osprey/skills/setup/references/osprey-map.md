# OSPREY map

Pointers only — every entry is a path to read or a command to run, so this stays true
as the framework grows. When you need a list (presets, artifacts, config keys,
providers), run the command and read the live output instead of recalling one.

## Install OSPREY

Four forms, all of which put `osprey` on the PATH so every verb below runs the same way:

| Form | Command | Upgrade |
| --- | --- | --- |
| Latest release | `uv tool install osprey-framework` | `uv tool upgrade osprey-framework` |
| A pre-release | `uv tool install --prerelease allow osprey-framework`, or `--prerelease allow "osprey-framework==<version>"` for one — the flag admits the matching `osprey-connectors` pre-release, a pin alone fails | `uv tool upgrade --prerelease allow osprey-framework` |
| Development version, `main` | `uv tool install git+https://github.com/als-apg/osprey.git@main` | `uv tool upgrade osprey-framework` |
| A branch (an upstream fix in flight) | `uv tool install git+https://github.com/<owner>/osprey.git@<branch>`, or `uv tool install --editable <clone>` | re-run the same command |

`osprey --version` before and after. A source checkout (`git clone` + `uv sync --extra
dev`) is the contributor's form, run as `uv run osprey …` from inside the clone; the
setup skill does not choose it, `/osprey:contribute` does.

## Ask the installation what exists

| Question | Command |
| --- | --- |
| Which presets ship with this version? | `osprey profile presets` |
| Which build artifacts does the framework manage? | `osprey scaffold list` |
| Which artifacts can the six profile lists name? | `osprey profile artifacts` — the emitted profile also offers unselected ones as commented entries in each list. A `web_panels:` entry outside this menu is valid when `config:` backs it with `web.panels.<id>.url` |
| What is the whole config surface, with defaults? | `osprey config --defaults` |
| What does a command accept? | `osprey <command> --help` |
| Is this profile or project safe? | `osprey audit <profile.yml\|project-dir>` |
| What is an existing deployment repo made of? | `osprey profile card [--json]` |

None of these needs a source checkout. `osprey profile presets`, `osprey profile artifacts`,
`osprey config --defaults` and `--help` run from any directory and take no `--repo` — the
artifacts menu is installation-wide, not a property of a repo; `osprey scaffold list`, `osprey profile
card`, `osprey scaffold pull`, `osprey scaffold tiers` and `osprey app` act on a deployment repo
(the nearest `profile.yml` at or above the working directory, or `--repo DIR`).

## Start a deployment repo

```
osprey init <dir> --preset <name>
```

`--preset` is required; pick one from `osprey profile presets`. By rule, a build starts
from `--preset hello-world`; `demo` is the reference example BUILD reads
key groups and skeletons from, and is never initialized (`references/map.md`, the
feature port). It refuses to re-materialize an existing repo's source zone unless
`--force` is given. `--set KEY=VALUE` bakes overrides into the written profile.

`<dir>` becomes a git repo that is the deployment, holding four zones:

| Path | What it is |
| --- | --- |
| `profile.yml` | SOURCE. The manifest: everything the preset configures, written out explicitly |
| `facility/`, `web/`, `tiers/`, `apps/`, `agent/watchdogs/`, `triggers.yml`, `agent/context/`, `agent/code_review/` | SOURCE. The material the manifest names — yours to edit. `tiers/` holds every login file, `apps/<name>/` one application per directory, `agent/watchdogs/<name>/` one watchdog's instructions, `agent/code_review/reviewer.md` the code reviewer's rules |
| `profiles/` | SOURCE. One `<name>.yml` host-variant overlay per variant the deployment has. Which one this host builds is the single line `OSPREY_PROFILE_VARIANT=<name>` in the git-ignored `.env.variant`; with none set, the tracked `profile.yml` builds |
| `agent/rules/`, `agent/skills/`, `agent/agents/`, `agent/commands/`, `agent/output-styles/`, `agent/hooks/`, `agent/mcp_servers/`, `ops/services/`, `ops/project/` | SOURCE. Convention directories: the directory name is the declaration, so there is nothing to list in `profile.yml`. `ops/project/` is the catch-all mirrored onto the built project's root |
| `.gitlab-ci.yml`, `ops/scripts/verify.sh` | SOURCE. Generated pipeline and post-deploy health check — emitted by `osprey scaffold ci` once the `deploy:` block is filled in, then re-emitted, never hand-edited |
| `ops/ci-extra.yml` | SOURCE. The facility's own CI jobs; written once, never rewritten |
| `.env` | SECRETS. Provider keys, plus the service tokens `osprey up` mints. Git-ignored, durable. `osprey init` always writes `.env.example` and `.env.shared`; it seeds `.env` only from what it already has — a key the shell exports, the preset's `env.defaults` — so a bare hello-world has no `.env` on disk until you create one from the example |
| `build/` | OUTPUT. Rendered by `osprey build`; git-ignored, 100% disposable |
| `var/` | STATE. Agent memory, sessions, audit log; git-ignored, durable. No build touches it |

Pull one piece of a preset's packaged data bundle into this repo with `osprey scaffold
pull <preset>[:path] [--list] [--force] [--with-content]`; the recipe lives in
`references/map.md` and `references/knowledge-starter.md`.

Write this repo's own login files from another preset's roster with
`osprey scaffold tiers --from <preset> [--force]`: one `tiers/<name>.yml` per tier
and per shared login. The recipe (the web-terminal step in BUILD) lives in
`references/map.md`. An application is a different thing: `osprey app new <name>`
copies the scaffold application into `apps/<name>/` and lists it under the
profile's top-level `apps:`, and `osprey app check` checks the ones listed.

Every verb finds the repo by walking up from the working directory, so none of them is
given a project or config path — `--repo DIR` overrides the starting point.
`profile.yml` is standalone and self-documenting — the preset's whole
configuration written out explicitly, with its comments, and no `extends:`. Read it; it
is the authoritative statement of what a profile can say. A file under `tiers/` is a
login. A tier is a small delta merged over the profile implicitly; a shared login
(`lists: own`) is a whole agent definition composed over the deployment's services,
data and provider, and named under the roster's `shared:`. Each file's header
comment says which it is.

Check an edited profile without building: `osprey validate`

`config:` entries use **dotted keys** (`system.timezone: "America/Los_Angeles"`) that
land at the matching nested path in the rendered `config.yml`; find the key you want
in the defaults above.

Build from the edited profile: `osprey build`

`osprey build` renders `build/`, and it also writes one thing back into the SOURCE zone:
`agent/context/<roster user>/.gitkeep`, one directory per entry in
`modules.web_terminals.users`, so per-user context has a home in version control. It
reports them as `seeded N empty context dir(s) in the profile`. They are yours from then
on — nothing removes them, so a roster entry deleted later leaves its directory behind and
every later build warns that `agent/context/` holds context for users not on the
roster.

## Read the source of truth

| What | Where |
| --- | --- |
| Bundled presets, their login files (`tiers/`) and applications (`apps/`) | `src/osprey/profiles/presets/` |
| Canonical example | the `demo` family in that directory |
| The `deploy:` block's shape and rules | `src/osprey/cli/build_profile_deploy.py` |
| Selectable model providers | `src/osprey/profiles/providers.yml` — the packaged catalog `osprey init` copies into the repo as `providers.yml`; `provider:` names one of its entries |
| Every config key the framework reads, and its default | `osprey config --defaults` (packaged ledger: `src/osprey/profiles/config_key_manifest.yml`) |
| Packaged data bundles a preset materializes | `src/osprey/templates/apps/` — `web/`, `agent/mcp_servers/`, `agent/context/` only; the facility a preset names is in `src/osprey/templates/facilities/`, and the config it ships is in the preset file, not here |
| The framework config template | `src/osprey/templates/project/config.yml.j2` — derived keys only (project layout, ports, `providers.yml`, profile fields) |
| Control-system connectors | `packages/osprey-connectors/src/osprey_connectors/` |

Open the preset file rather than describing it from memory: safety posture, enabled
servers, and artifact selection all live in the file and all change.

The `deploy:` block carries a profile's deployment coordinates, and its module is the
whole schema: the dataclasses there give every key and its type, and
`parse_deploy_block` gives every rule — what is required when, what a value may say,
and the keys it rejects by name because the profile already owns that fact somewhere
else. It reports all problems in one pass, so writing the block and then running
`osprey validate` is the fastest way to check it. The block is optional; a
profile that only ever builds locally has none.

## Without a source checkout

Everything under `src/osprey/` ships in the wheel. From a pip install:

```python
import osprey; from pathlib import Path
Path(osprey.__file__).parent   # -> installed osprey package root
```

Join the paths above onto that root, dropping `src/osprey/`. A
`packages/<dist>/src/<pkg>/` path joins onto that package's own root instead
(`Path(osprey_connectors.__file__).parent`, `Path(osprey_facility.__file__).parent`).
Two live schema examples that document themselves inline, worth opening verbatim:

- `schema/core.yaml` under the `osprey_facility` package root
  (`packages/osprey-facility/src/osprey_facility/` in a checkout) — the facility
  record schema, every slot of a place, device, channel, group and model described
  in place.
- `templates/facilities/example/` — the reference example's facility sources, the
  worked instance of that schema.

## Adjacent skills

These ship in the same plugin, at `plugins/osprey/skills/` in the OSPREY
repository — outside the wheel, so the join above does not reach them.

- `/osprey:panel` — web-panel authoring.
- `/osprey:upstream-scout` — investigates a candidate framework gap; launched in the
  background by the setup skill, or on its own.
- `/osprey:contribute` — the branch-to-PR journey the scout's branch path hands off to.
