# Porting map, feature checklist and the feature port

MAP turns the locked status quo into one verdict per element. BUILD decides the feature
areas of the reference example, then executes verdicts and adoptions against a
`hello-world` base through one fixed sequence, the feature port. This file carries the
vocabulary, the cards' contents (their shape is `references/cards.md`), and the recipes
that make a verdict actually land.

Read the map from live sources, never from memory: the locked status quo, `osprey profile
artifacts`, the emitted `profile.yml` (its commented blocks are the catalog of optional
top-level features), and `src/osprey/profiles/presets/demo.yml`, the
reference example — it ships every config key it configures, each on the line that
documents it, grouped under `# ── <Area> ──` headers inside `config:`.

Two menus are not in the profile. The provider list is `providers.yml` beside the profile —
the packaged catalog `osprey init` copies into the repo; `provider:` names one of its
entries. The connector list is in `osprey init --help`, under `--set connector`. The emitted profile's comments explain the one value each key
carries, not the menu it was chosen from.

## Verdict vocabulary (closed)

One verdict per element. Nothing outside this list.

| Verdict | Meaning | Lands as |
| --- | --- | --- |
| `port` | Still needed, no native equivalent | A copy from the old repo, unchanged, or a convention directory |
| `native` | OSPREY now covers it | Dropped; the native artifact is selected in `profile.yml` instead |
| `placeholder` | Reference-facility material the old deployment carried as a stand-in | `refresh`: the current OSPREY skeleton or template for that path, via `osprey scaffold pull`, provenance `pulled`. `localize`: a facility-named stub in the stated form, provenance `stated`. Either way, curation owed |
| `obsolete` | No longer serves a purpose, such as era machinery | Dropped, with a one-line reason |
| `gap` | The facility needs it, OSPREY cannot express it | Upstream candidate; offer `/osprey:upstream-scout` |
| `unknown` | Purpose unclear | One question to the user, then a real verdict. Never ships as a verdict |

**Recognizing a placeholder.** The test is content, not path: the file still describes
the reference facility rather than this one. The list of paths that arrive that way is
`references/knowledge-starter.md` §7. Demo content is never `obsolete` — `obsolete` says
the *purpose* is gone, and a facility that carried a demo vocabulary still needs a
vocabulary.

**Recommended answer per placeholder row.** `localize` when DISCOVER recorded a facility
counterpart for it (the user named their own subsystem, their own vocabulary term, their
own lattice); `refresh` otherwise. A `localize` on a path that a harvest will fill is
still `localize`: the stub is written now, the harvest overwrites it with `--force`
later.

## The porting-map card

Shape: PORTING MAP in `references/cards.md`. `?` rows first, then one box per verdict
in the vocabulary's order. Right-hand column: the path it lands at or the command for
`port`; the native artifact for `native`; `refresh · <what is pulled>` or `localize ·
<stub name>` for `placeholder`; the reason for `obsolete`; the `short-id` for `gap`.

Confirmed, it is written to INTERVIEW.md under `## Porting map (locked)` and is not
reopened for the rest of the run. `modify` edits rows and re-renders the card.

A status quo with no elements (`generation: none`) has nothing to map: render no
porting-map card, and lock `## Porting map (locked)` as `none`. The three facts at the end
of MAP are then this phase's card, MAP FACTS in `references/cards.md`, confirmed the same
way, so every phase still ends in one card and one AskUserQuestion. Confirmed, it goes
under `## Porting map (locked)`, below the word `none`.

## Questions at the end of MAP

MAP ends with three facts. Ask only for the ones the inventory did not yield, and say
where each one came from when it did:

- **Facility name**, written as `name:` in `facility/identity.yaml`.
- **Timezone**, as an IANA name for `system.timezone`.
- **Project name**, which becomes the repo directory, and which the web container
  names are built from.

Only the last is an `osprey init` argument. `osprey init <project name>` takes no other
fact; only the timezone is an `osprey set` key, applied to the emitted profile
afterwards.

## The feature checklist

BUILD's card. One row per feature area of the reference example, decided `adopt` /
`later` / `never`. The proposed verdict comes from the stance in `SKILL.md`: `adopt`
when DISCOVER recorded the source the area consumes, `never` when the facility has no such
thing — and the reason is that fact, in plain words. `later` is never proposed: it is the
user's override for an area whose source exists but is not at hand, and an `adopt`
stays recommended until the user says so. Two areas consume no facility source:
AGENT RECORD is always `adopt` (every deployment runs it and it needs nothing from the
facility), DEPLOYMENT is proposed `later` unless the user named a deploy host
(the block is filled once the deployment leaves the laptop). The user changes any other
area on the card.

The areas are read from the reference profile, not from this file. List the section
headers of `demo.yml` (`grep -nE '# ── |^[a-z_]+:'`) and the menu from `osprey
profile artifacts`, and give every section that configures something a facility
could adopt one row. The table below is the areas as of this writing and where
each one's components sit; a section it does not name is still a row, with its
components read from the section's own comments, and a row whose section is gone
is dropped.

| Area | Source it consumes | Components, read from `demo.yml` |
| --- | --- | --- |
| LOGBOOK | a facility logbook | `# ── ARIEL logbook search` and `# ── Logbook composition` key groups; `services.postgresql.*`; `ariel` in `web_panels`; agent `logbook-deep-research`; shared login `logbook` (`tiers/logbook.yml`, named under `shared:`); `facility/ariel/vocabulary.yml` |
| KNOWLEDGE | documentation, an IOC database, a device list | `# ── Facility knowledge` group; `services.qmd.*` and `services.graphdb.*`; `okf` in `web_panels`; agents `facility-knowledge`, `facility-knowledge-graph`; shared login `knowledge` (`tiers/knowledge.yml`, named under `shared:`); `facility/knowledge/`; the build's graph view |
| CHANNEL FINDER | a channel list, CSV, IOC database, or an MML export | `channel_finder_mode` (`in_context`, `hierarchical` and `middle_layer` read the view the build writes under `build/data/channel_finder/`, `graph` reads the graph store; the build writes each from the facility file), `# ── Channel finder` group; agent `channel-finder`; shared login `channel-finder` (`tiers/channel-finder.yml`) |
| WEB TERMINALS | named operator roles | `# ── Web terminal` and `# ── Multi-user web terminals` groups (`modules.web_terminals`, `deploy.fqdn`, the floor keys); the login files in `tiers/`, one per tier and one per shared login the roster names under `shared:`; the login wall |
| SIMULATION | a simulator or lattice the facility runs | `virtual_accelerator:`, `bluesky:`, `bluesky_web:`, `va_archiver:` blocks; agent `pyat-specialist`; skills `bluesky-*`; `osprey sim apply` for scenarios; `facility/simulation/models.yaml`, `facility/simulation/decks/`, `facility/simulation/measurement/` and `facility/simulation/scenarios/` (written by `osprey facility import mml`, or authored) |
| EVENT DISPATCH | a trigger source (facility events) | `dispatch:` block; `events` panel; `dispatch.triggers` |
| AGENT RECORD | nothing external | top-level `agent_record:` block (`backend`, `retention_days`, `readers`) |
| DEPLOYMENT | a CI platform and a deploy host | `deploy:` block; `osprey scaffold ci` |
| OPERATOR SCREENS | control-room screens to port or build | `canopy` in `web_panels` and `default_panel`; skills `canopy-*`; the `canopy-payload` step under `lifecycle.pre_build`, which needs a prebuilt payload named by `OSPREY_CANOPY_PAYLOAD` — with none the build leaves the panel out and says so |
| WATCHDOGS | a rule the facility wants every prompt judged against | top-level `watchdogs:` block (shipped `enabled: false`); `agent/watchdogs/<name>/` instructions; `osprey watchdog replay` before relying on one |
| APPLICATIONS | a physics tool the facility wants as a panel the agent can also drive | top-level `apps:` block, one `apps/<name>/` directory each; `osprey app new <name>`, `osprey app check`; none is on in the reference example |

Read the component list from the preset each time — the table says where to look, the
file says what is there. Skills and panels that exist only to show the reference
deployment off (`demo-gallery`, `demo-ui`, `panel_presets`, artifact categories) are
one DEMO SURFACES row, proposed `never`, reason "reference deployment only".

Confirmed, the card is written to INTERVIEW.md under `## Features (locked)`. `later`
rows go to Deferred with what unblocks them; `never` rows go to Decided with the reason.
Adopting an area later is a resume: the row flips and the feature port runs for it.

## The feature port

Every `adopt`, and every `port` verdict on a data path, lands through this sequence and
no other. It is what keeps the profile complete and the data facility-owned.

1. **Keys.** In `demo.yml`, find the area's `# ── <Area> ──` group inside
   `config:`. Copy the whole group into the emitted profile's `config:` block, comments
   included — after its last key, before the top-level `requires_osprey_version:`. A repo that was already
   `osprey init`-ed from that preset carries the same keys in its own `profile.yml`, so
   copy from there when you have one. From a pip install, the preset sits at
   `profiles/presets/demo.yml` under the package root
   (`references/osprey-map.md`, "Without a source checkout").
2. **Values.** Replace every facility-specific value in the copied group with
   `osprey set config.<dotted key>=<value>`: paths, URLs, adapter names, the facility's
   own terms. A value that is the reference facility's and has no replacement yet stays,
   and its path gets a ledger row reading `reference facility` — the CLOSE gate will
   block on it, which is the point.
3. **Service.** Copy the area's `services.<name>.*` keys the same way, and add the name
   to `deployed_services`. The comments say which keys go together (`qmd` and `graphdb`
   each travel with their `services.<name>.*` keys: remove both or neither).
4. **Panel.** Add the area's panel to the profile's top-level `web_panels`. A shared login
   whose `default_panel` names it must be under `shared:`, and the reverse: a panel no
   login lands on is a tab the deployment has to serve for a reason.
5. **Artifacts.** Add the area's agents and skills to the six lists in the profile,
   from `osprey profile artifacts`. An area that brings a shared login adds its
   `tiers/<name>.yml` (`osprey scaffold tiers --from demo` writes it, with the
   others) and its name under `shared:` in the same step.
6. **Data.** Land the area's data path: a skeleton via `osprey scaffold pull
   demo:<path>` (never `--with-content`), the facility's own file on a
   `port` verdict, or a built file from the harvest (`references/knowledge-starter.md`).
   Then the wiring rule: set every config key that binds that path, from the group you
   copied in step 1. Files nothing points at are invisible to the build.
7. **Ledger.** One row per path and per service block that landed, in the same step
   (`SKILL.md`, INTERVIEW.md format).
8. `osprey validate`.

Worked example, the facility knowledge bundle:

```
osprey scaffold pull demo:facility/knowledge
osprey set config.facility_knowledge.bundle_path=facility/knowledge
```

plus `okf` in the profile's top-level `web_panels` list, which is what renders the
KNOWLEDGE tab against that bundle. The pull brings the directory skeleton and the
`index.md` files only. Stub authoring, the harvest and `osprey knowledge regen-index`
are in `references/knowledge-starter.md`.

Worked example, the logbook:

```
osprey set config.ariel.ingestion.adapter=<registry name>
osprey set config.ariel.ingestion.source_url=<the facility's logbook endpoint or export>
```

The adapter list is `osprey ariel ingest --help` (`-a`) and
`<OSPREY_ROOT>/services/ariel_search/ingestion/adapters/`; a facility whose logbook has no adapter uses
`generic_json` over an export and logs a `worked-around` candidate for the native
adapter. `facility/ariel/vocabulary.yml` arrives as a `localize` stub, never as the
reference example's concepts.

## The web-terminal recipe

Multi-user web terminals are absent from hello-world's emission, so they are one feature
port with extra steps: the tier files in the reference example are deltas against the
demo base, its shared logins are written for that base's services, and
several of that base's facts leak out of the block.
Copying only the `modules.web_terminals` block does not validate and does not build on
a hello-world base. Run all seven steps, in order.

1. `osprey init <name> --preset hello-world`.
2. From `src/osprey/profiles/presets/demo.yml`, copy the
   `modules.web_terminals:` block **and** the setup-tool deny into `profile.yml`. They go
   inside `config:`, after its last key, before the top-level
   `requires_osprey_version:`.

   ```yaml
   claude_code.permissions.deny:
     - mcp__osprey_workspace__setup_patch
   ```

   Then set the three switches hello-world wrote as `true` to `false`, where they
   stand:

   ```yaml
   web.config_panel.enabled: false
   web.scaffold_gallery.write_enabled: false
   web.terminal: false
   ```

   Why: these four keys are the floor, the doors onto editing the deployment. A
   hello-world base opens all four for its one user, and left that way every login
   of the stack holds them. The admin tier lifts each back by name. A switch is
   closed when absent, so deleting its line does the same as `false`; the deny has
   to be written. Nothing reports an open floor: validate passes, and the build
   closes the doors on shared logins only. It is posture, so close all four, or
   record the decision to leave one open in INTERVIEW.md.

   Two things arrive inside the pasted block that do not belong on this base:

   - **`landing.notices:`** names `web/landing/working-safely.md`, which hello-world does
     not ship. Nothing reports the missing file — validate and build both exit 0 and
     render the dead path into every login's config. Delete the key. Dropping it is what
     yields OSPREY's built-in safety notice; a facility that wants its own notice writes
     one as a `stated` file and points the key at it.
   - **The demo logins `alice`, `bob` and `carol`** under `users:`. This is the step where
     they leave; the rule is `references/knowledge-starter.md` §6.
3. `osprey scaffold tiers --from demo`. The pasted block names a
   `default_tier`, the tiers its roster entries use and the shared logins under
   `shared:`, and until each has its file validate refuses and names the verb that
   writes it. The verb writes `tiers/<name>.yml` for every tier the roster names and
   for every shared login under `shared:`, all of them; there is no selection
   flag, so pruning is the next step. Nothing lands in `apps/`: that directory is
   for applications (`osprey app new`), which this recipe does not touch.
4. Prune to what the user named and what this base serves. That ordering is one rule
   and it lives in `references/knowledge-starter.md` §6.
   - **Dropping a tier** is three deletions that go together: `tiers/<name>.yml`, every
     roster entry under `users:` whose `tier:` names it (and any
     `authorization.roles.<role>.tier` that does), and, once a build has seeded them,
     those users' `agent/context/<user>/` directories (step 7). `default_tier`
     must still name a surviving tier.
   - **Dropping a shared login** is three deletions too: `tiers/<name>.yml`, its name
     under `shared:`, and its seeded context directory. A `shared:` name with no file
     fails validate with the remedy to scaffold it back.

   **A shared login whose panel or store this base does not run is dropped or
   rewired.** A hello-world base declares `services: {}`, so a login that opens a
   service-backed panel would put a landing card in front of nothing; it comes back
   with its area's feature port, which adds the service block, the `shared:` name and
   the panel together. A login that reads channels from a graph store this base does
   not deploy moves to a file-based `channel_finder_mode`, and the subagent and
   server that read the graph leave in the same edit.
5. Open every surviving `tiers/<name>.yml` and delete the whole `web_panels:` key
   wherever it names only panels this deployment does not have. Delete the key rather
   than emptying it, so the tier carries no panel selection at all and the host's list
   stands.
   Why: the write-capable tiers list panels that need service blocks a hello-world base
   does not deploy. The general rule is to remove from each tier every panel this
   deployment lacks. A shared login's file is a whole agent definition, so prune its
   own `web_panels` the same way.
6. Check `default_panel` in each surviving login file. It must name a panel that is in
   the profile's top-level `web_panels`. A login whose `default_panel` names a panel
   the host does not select fails `osprey build`. Validate does not catch it; build
   does. So the host's minimum list is exactly the `default_panel` values the
   surviving logins name. Extra panels are legal, but each one is a tab this deployment has to serve,
   so add them through the feature port above, not by habit.
7. `osprey validate`, then `osprey build`.

   The build writes into the SOURCE zone as well as `build/`: it seeds
   `agent/context/<roster user>/.gitkeep`, one directory per roster entry. Delete
   a roster entry afterwards and its directory is left behind — remove it in the same
   edit, or every later build warns that `agent/context/` holds context for users
   not on the roster. Each seeded directory is a ledger row (`built`, this facility).

`tests/cli/test_setup_web_terminal_path.py` in the OSPREY repository drives this recipe
end to end, so a step that stops working fails there rather than in a run.

## Base demo material

hello-world emits two demo items of its own. Both are ledger rows from the first step.
`osprey scaffold pull demo --list` never surfaces the first, because it reads
the reference example, not what hello-world emitted; it does list the second, as the
reference example's own copy — never pull it.

- **`agent/mcp_servers/example_server`**, the worked MCP example. `keep` leaves it as the
  example the facility edits into its own first server; `remove` deletes the
  `example_server` entry under `mcp_servers:` in `profile.yml` and the
  `agent/mcp_servers/example_server/` directory together. One without the other costs every
  session a 20 second wait for a server that cannot start.
- **`facility/limits.yaml`**, written already populated with three records for
  the demo facility's channels: two setpoints with `min_value` / `max_value` bounds and
  one channel marked `writable: false`. The build renders the records into the limits
  database, `build/data/channel_limits.json`, and every write is checked against
  that; a channel with no record follows `control_system.limits_checking.mode`
  (`optional` on this base). `keep` is honest only once the facility's own channels
  are the ones in the file, which they never are on a fresh build; otherwise empty it
  to `records: []`, or replace its records with the facility's own. A profile's own
  `channel_limits.json` stops the build. The states are
  `references/knowledge-starter.md` §5.

## Hand-off to the devil's advocate

CLOSE passes every locked card — status quo, porting map, features — marked
**reference, do not reopen**. They are locked decisions, not proposals. The ledger and
the gate's result go with them, so the reviewer checks the ledger's claims rather than
rediscovering the tree.
