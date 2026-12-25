# Say which machine each plan lane runs plans on

The Bluesky plan lane runs plans on one machine. The session compares that
machine with its own control target before it queues a plan, so the build now
refuses a lane whose machine is unknown, has no address, or is stated wrongly.

`services.bluesky.target` names the machine, under `config:`:

| Target | Machine |
| --- | --- |
| `live` | The facility's own machine |
| `va` | The simulator this deployment runs |
| `standin` | The stand-in, the second simulator that `virtual_accelerator.standin` starts |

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

- **That machine is right.** Delete `services.bluesky.target`. When an overlay
  inherits it, state the right target in the overlay instead.
- **The target is right.** The lane has to reach the other machine. For the
  facility's machine beside a simulator, take the simulator out of that build
  with `virtual_accelerator: null`, and pass the gateway address as above.
  A simulator with `serving: in_process`, a stand-in, and a control system other
  than EPICS decide the lane's machine themselves. There, change
  `control_system.type` to the type of the machine you want.
- **Both are needed.** With `control_system.type: epics`, set
  `second_lane: true` under `bluesky:`. The build then runs one lane for each
  machine, and `bluesky` is the lane for `live`.

## A file in another place

A file in another repository, or behind a link, is changed where it lives.
Update the link or the submodule here afterwards.

Run `osprey upgrade` again when the list is empty.
