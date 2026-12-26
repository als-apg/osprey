# Say which machine each plan lane runs plans on

A Bluesky plan lane runs plans on one machine. The build now refuses a lane
whose machine is unknown, has no address, or is stated wrongly.

`services.bluesky.target` names the machine, under `config:`:

| Target | Machine |
| --- | --- |
| `live` | The facility's own machine |
| `va` | The simulator this deployment runs |
| `standin` | The stand-in, the second simulator that `virtual_accelerator.standin` starts |

The lane is `services.bluesky`. `bluesky.second_lane: true` adds a second one,
`services.bluesky_va` or `services.bluesky_live`. When the line names one of
these, write its key in place of `services.bluesky` below.

Each line of the list names one place by file and line. A repository has one
build for `profile.yml` alone and one for `profile.yml` with each overlay in
`profiles/`. The line names the builds when only some of them are refused.

## The question

**On which machine should each of these builds run plans?** Where the address
comes from the host, look up what `EPICS_CA_NAME_SERVERS` or
`EPICS_CA_ADDR_LIST` holds on every host that runs the build. Ask the person who
runs the gateway when it is not clear. Never guess: `va` on a lane that reaches
the real machine lets plans meant for the simulator move it.

When two hosts reach different machines, give each its own overlay with its own
target.

## Which file to change

- A key in `profile.yml`, or in a base, reaches every overlay on top of it. When
  only one overlay is refused, make the change in that overlay.
- An overlay can state another target. It cannot shorten a list: `env` in an
  overlay adds to the inherited one. It drops a name with `exclude`, shown below.
- Spell the keys dotted, `services.bluesky.env` and `services.bluesky.target`, in
  every file. `exclude` does nothing, without an error, when the profile nests
  them under `services:`. A nested `services:` block also replaces dotted keys
  above it.

## No `services.bluesky.target`

The line says that a host address is passed to the lane, or that a worker
outside this deployment runs the plans. Add the machine it reaches:

```yaml
config:
  services.bluesky.target: live
```

## No Channel Access address

The lane reaches nothing. Choose one:

- **The facility's machine.** Pass the gateway address from the host and name
  the machine. `EPICS_CA_NAME_SERVERS` has to be set to `<host>:<port>` in `.env`
  on each host.

  ```yaml
  config:
    services.bluesky.env: [EPICS_CA_NAME_SERVERS]
    services.bluesky.target: live
  ```

- **The simulator.** Run it beside the lane. Remove a
  `services.bluesky.target` that names another machine, or state `va` over it.

  ```yaml
  virtual_accelerator: {}
  ```

An overlay with its own `extends:` does not get what the base of `profile.yml`
says. State these keys in the overlay, or in the base it names.

## A host address on a lane the build addresses itself

The build gives the lane an address when the deployment runs the simulator, when
its control system is the stand-in, and for both lanes of `bluesky.second_lane`.
With a second address from the host, the lane may reach either machine.

- **No build needs the host address.** Delete the name from the `env` list. With
  `bluesky.second_lane`, the lane for the facility's machine takes
  `EPICS_CA_NAME_SERVERS` from the host without being told.
- **An overlay adds the simulator, and `profile.yml` needs the host address.**
  Drop the name in the overlay. When `profile.yml` states a target, state the new
  one too:

  ```yaml
  # profiles/simulator.yml
  virtual_accelerator: {}
  exclude:
    config:
      services.bluesky.env: [EPICS_CA_NAME_SERVERS]
  config:
    services.bluesky.target: va
  ```

## A target the build contradicts

The build wires the lane to the machine the line names last, whatever the target
says.

- **That machine is right, or `second_lane` is on.** Delete the `target` of that
  lane. When an overlay inherits it, state the machine the line names last in the
  overlay instead.
- **Plans should run on both machines.** Delete `services.bluesky.target` and turn
  the second lane on. With `control_system.type` `epics` or
  `virtual_accelerator`, one lane is then for `live` and one for `va`. The one
  for `live` takes `EPICS_CA_NAME_SERVERS` from `.env` on the host.

  ```yaml
  virtual_accelerator: {}
  bluesky: {second_lane: true}
  ```

- **The target is right, and there is one lane.** Make the edit for that target.
  Where it changes `control_system.type`, every session works on that machine by
  default: ask first.

  `live`. For a control system other than EPICS, write its own type and leave out
  the `env` line:

  ```yaml
  virtual_accelerator: null
  config:
    control_system.type: epics
    services.bluesky.env: [EPICS_CA_NAME_SERVERS]
    services.bluesky.target: live
  ```

  `va`:

  ```yaml
  virtual_accelerator: {}
  config:
    control_system.type: virtual_accelerator
    services.bluesky.target: va
  ```

  `standin`:

  ```yaml
  virtual_accelerator: {standin: true}
  config:
    control_system.type: standin
    services.bluesky.target: standin
  ```

After either of the last two, correct what else the profile says:

- Change a top-level `connector:` instead of `control_system.type`; it wins.
- For `live` alone, delete every key below
  `control_system.connector.virtual_accelerator`. When it comes from
  `extends: hello-world`, it cannot be deleted: run both machines instead.
- For the others, change
  `control_system.connector.virtual_accelerator.serving: in_process` to
  `container`, and delete `evolve` and `response_delay_ms` beside it. Delete
  `EPICS_CA_NAME_SERVERS` and `EPICS_CA_ADDR_LIST` from `services.bluesky.env`.
- With `control_system.type` `virtual_accelerator` or `standin`, replace
  `archiver.type: mock_archiver` by the archiver you use, or by `no_archiver`.

## A file in another place

A file in another repository, or behind a link, is changed where it lives.
Update the link or the submodule here afterwards.

Run `osprey upgrade` again when the list is empty.
