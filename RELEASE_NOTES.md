# Osprey Framework - Latest Release (v2026.12.0)

**The facility tree is regrouped and the facility description moves to its own
package, `osprey-facility`.**

Install with

    uv tool install osprey-framework

It requires `osprey-connectors>=2026.12.1` and `osprey-facility>=2026.12.2`,
each released on its own version stream; a deployment that pins versions pins
all three.

## Upgrading from 2026.11.1

Upgrade OSPREY in every deployment first, then run

    osprey init --revalidate

in each one. Every command that reads a deployment stops on a tree still laid
out the old way and prints the lines that move it; `--revalidate` runs them.
Then run `osprey build`.

Each item is an entry marked **Breaking change** or **Rebuild required** in
`CHANGELOG.md`, section 2026.12.0, which states it in full.

- **Facility tree.** Under the facility source directory, the vocabulary files
  move to `vocabulary/`, the model, deck, measurement and scenario files to
  `simulation/`, and the fix, document and policy files to `provenance/`.
  Authored `deck:` values gain the `simulation/` prefix.
- **Deployment root.** `data/` is gone: `data/facility/` is `facility/`, and the
  landing page and CANOPY content are under `web/`. Agent sources (`rules/`,
  `skills/`, `agents/`, `hooks/`, ...) are under `agent/`, and `services/`,
  `project/`, `scripts/`, `osprey.service` and `ci-extra.yml` under `ops/`.
  Leftovers in `data/` and paths inside your own scripts, Dockerfiles and CI
  extras are listed for you, not moved.
- **A machine repository mounted from another repository** is moved in that
  repository, after every deployment that mounts it has upgraded OSPREY.
- **Facility description package.** `osprey.facility.*` and
  `osprey.simulation.sessions` are imported from `osprey_facility`; measurement
  kinds register under the `osprey_facility.kinds` entry-point group.
- **Panels command.** `osprey facility panels` is the `osprey-panels` command
  of the `osprey-panels` package, installed from a checkout; it is not on PyPI.
- **Apps.** Every `app.yml` declares `contract: 1`. `osprey.apps.sdk` no longer
  exports `closed_orbit_models`, `model_members`, `Member`, `ModelMembers`,
  `prewrite_verdict` and `WriteVerdictView`.
- **Orbit bump application.** It is removed; delete `apps/orbit-bump/` and its
  `apps:` entry. The Bluesky plan `orbit_bump_sweep` stays.
- **Example facility.** The synthetic line `LINE` is gone, and the booster's
  bends and quadrupoles are driven by one supply per family.
- **Retired profile spellings.** `osprey build` and `osprey validate` refuse a
  profile that still uses one; until 2026.11.1 they built with a warning.
  `--revalidate` rewrites the old roster keys and layer directory,
  `writes_enabled`, an `approval.tools` policy for a switch-governed tool and a
  landing section of `type: apps`. By hand: move `control_system.write_tools`
  entries to their server's `mcp_servers.<server>.writes`, list every tool
  that writes there, and replace a `writes_check` hook preset on a facility
  server with `writes:`. Each error names the key and its fix.
- **Doors that are now closed unless stated.** The raw terminal beside the
  agent needs `web.terminal: true`, and the Config panel and the scaffold
  gallery's writes need `web.config_panel.enabled` and
  `web.scaffold_gallery.write_enabled`. The `admin` tier and the `hello-world`
  preset set them; a profile of your own that relied on them states them.
- **Login passwords.** A published starting password is `password:` on the
  login's entry under `modules.web_terminals.users`. A profile that still
  declares `env.defaults.OSPREY_AUTH_PW_<USER>` is refused; `--revalidate`
  deletes the ones a preset wrote. Existing logins keep their passwords.
- **Registry deployments.** A `deploy:` block in registry mode now pulls the
  service images too and builds none on the host; `prebuilt_images: false`
  under `config:` keeps a host building them.
- **ALS-APG models.** `claude-fable-5-1` and `claude-sonnet-5` are no longer
  served; a `providers.yml` that names one on `als-apg` switches to a current
  model.
- **Rebuild.** `osprey up` refuses a build made before this release unless you
  pass `--as-built`; the python executor runs no agent code on it.

Also in this release: a deployment brings its own simulation engine packages
(`simulation/engines.yaml`) and a third engine, `ladder`, ships; `osprey
facility export mml` writes an mml configuration from the facility description;
a `lattice` app computes optics, chromaticity, apertures and tune footprint of
the facility's decks (off by default); Bluesky plans move positioners and
trigger detectors, and a queued plan waits for write approval at *asked*;
CANOPY screens queue plans, save and restore value sets, and are served from
host directories; the web terminal switches between light and dark, shows the
write requests that wait for your approval, and can put its landing page behind
sign-in; the OPTIMIZER panel is rebuilt around a runs list, a review before
Start and each knob's setpoint history.

The sections below are the 2026.11.0 notes, written for an upgrade from
2026.6.2.

## What changed since 2026.6.2

- **A deployment is a profile.** `profile.yml`, `tiers/`, `apps/` and
  `data/facility/` are rendered by `osprey build` and run by `osprey up` as
  named containers behind a login service. The application presets and the
  `mock` control system are gone: the one stand-in is the virtual accelerator,
  served from its container or in process.
- **One write switch.** Hardware writes follow a three-position switch per
  machine (`off`, `asked`, `allowed`) under a tier ceiling. It is off on every
  machine until someone turns it on. The agent's tools, Python runs, notebooks,
  Bluesky lanes, dispatch and apps share one write verdict, and every refusal
  names its reason.
- **The machine is described once.** `data/facility/` drives the limits, the
  channel-finder index, the simulator, the knowledge graph and the pyAML
  configuration; hand-written copies of those views are refused.
  `osprey facility import mml` brings a Middle Layer export in.
- **A multi-user web terminal.** Sign-in by password, OIDC or token; each card
  on the landing page is a login file in `tiers/` that says what it may do and
  who may open it; a labelled sidebar of dockable panels; an operator chat; and
  an agent record that keeps every session, write and audit event, with an
  Activity page over it.
- **Apps.** A facility adds its own tools as `apps/<name>/` with one manifest:
  a backend container, a panel in the sidebar, tools and skills for the agent.
  Their writes pass the same tier, switch and approval as every other write.
  `osprey app new` and `osprey app check` make and check one.
- **Supervisors on the write path.** Safety watchdogs judge each operator
  prompt and can hold a session's writes; a second agent can review the agent's
  Python before the operator is asked to approve it. Both are off by default.
- **More routes in and out.** Event dispatch with triggers, Bluesky plans
  through a queue server, chat bridges for Slack, Google Chat, Nextcloud Talk
  and Microsoft Teams, and the optimizer as its own package,
  `osprey-optimizer`, whose runs write under one bounded authorization a
  person approves.
- **Connectors are their own package.** `osprey-connectors` carries the EPICS,
  DOOCS, virtual accelerator and archiver adapters and is released separately.

## Upgrading from 2026.6.2

Run `/osprey:setup` (the OSPREY plugin) to migrate a deployment, or start from
the `demo` or `hello-world` preset. `osprey build` stops on most of the items
below and names the fix. The ones a 6.2 deployment meets first:

1. `osprey deploy` and `osprey claude` are gone, and `osprey config` only
   shows the configuration: use `osprey init`, `set`, `build`, `up`, `down`
   and `web`. `osprey ariel web`,
   `artifacts web` and `channel-finder web` are `osprey web`.
2. `app_template:` and the application presets are gone, and `project_name:`
   is required in the profile.
3. `control_system.type: mock` is retired: use `virtual_accelerator` with
   `serving: in_process`.
4. Writes are off after the upgrade. Set `control_system.writes` on the tiers
   that should write, then turn the switch on per machine. Raw client puts in
   Python (`caput`, `PV.put`, caproto, DOOCS, PyTango) are refused: use
   `osprey.runtime.write_channel` or `write_channels`.
5. API keys are no longer taken from the shell: write them into the project
   `.env` (`.env.example` is the template).
6. Choose `modules.web_terminals.auth.method`. `none` means open, and
   `osprey up` refuses an open deployment that exposes a shell, a launch token
   or the notebook panel.
7. Ports move to `deployment.port_base` (10000) and containers are named
   `<project>-nginx`, `-auth` and `-web-<user>`: update bookmarks, firewall
   rules and systemd units.
8. Connector imports move from `osprey.*` to `osprey_connectors`. `timeout`
   is `timeout_s`, and aioca replaces pyepics.
9. `facility-config.yml`, `data/mml/`, hand-written channel-finder databases
   and `data/channel_limits.json` are replaced by `data/facility/`.
10. Agent tools were renamed (`artifact_*`, `ask_channels`, `run_sql`), and the
    write result vocabulary changed (`confirm` replaces `verification_level`):
    update custom prompts, rules, allow-lists and anything that parses results.
11. ARIEL: run `osprey ariel migrate`, create the read-only database role and
    set `ARIEL_DB_READONLY_PASSWORD`.
12. The Tuning, Health and Lattice panels are removed.
13. `claude_code.models` is `claude_code.aliases`, and `claude_code.cli_version`
    must be one exact version.
14. After upgrading, rebuild rendered pyAML views with `osprey build`; a view
    written before fails to load.
15. A registry mirror must carry `library/node:22-bookworm-slim`
    (`images.base_registry`): the images take Node 22 from it.
16. Run `osprey vendor fetch` to refresh the vendored browser libraries of an
    existing checkout (DOMPurify and KaTeX security updates).

The full list, each with its migration, is under **Breaking changes** in
`CHANGELOG.md`, sections 2026.9.0b1 to 2026.11.0.

## Known limits

- The write switch does not yet govern PVAccess puts (p4p `Context.put`, pvaPy
  `Channel.put`) from the Python executor and notebooks: they keep their
  approval ask and limits check.
- External-worker Bluesky lanes, and plans that reach a queue other than
  through OSPREY, are not governed by the write switch: they run at the lane's
  ceiling.
- Scheduled and triggered dispatch jobs cannot write.

## Not tested for this release

2026.11.1 was cut without the pre-release documentation sweeps, the
clean-environment test pass and the review of the documentation videos; its
gate was the full CI run on the released tree. The list below is from 2026.11.0.

- The MATLAB Middle Layer export parity tests (no licensed MATLAB on a test
  host).
- The vLLM route of the OpenAI-compatible provider (no vLLM server).
- One agent-record request answered 401 in a single local test run; it did not
  recur and is not explained.

See `CHANGELOG.md`: section 2026.11.0 for what changed since 2026.9.0b3.
