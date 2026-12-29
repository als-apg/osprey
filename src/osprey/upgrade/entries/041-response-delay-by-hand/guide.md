# Settle each `response_delay_ms` that is left

`response_delay_ms` sets how slowly the simulator answers. Only the simulator
that runs in process reads it. The build refuses the key where the simulator
runs in its container, and always under `control_system.connector.standin`.

Each line of the list names one key by file and line, and where each build that
reads it runs the simulator. A repository has one build for `profile.yml` alone
and one for `profile.yml` with each overlay in `profiles/`.

## The question

**Does any build need the delay?** If none does, delete the key. That is right
for every line of the list. If one does, keep the key only where that build
runs the simulator in process.

## One build runs in process, another in its container

An overlay cannot take away a key that `profile.yml` states. Setting it to
`null` there does not help: the build refuses the key whatever its value. So the
key has to leave `profile.yml`, or the base both builds read.

| Where the simulator runs in process | What to do |
| --- | --- |
| Nobody needs the delay | Delete the key. |
| In an overlay | Move the key into that overlay. |
| In `profile.yml`, and an overlay runs the container | Move `serving: in_process` and the key into an overlay of their own. |

The last case looks like this:

```yaml
# profiles/in-process.yml
config:
  control_system.connector.virtual_accelerator.serving: in_process
  control_system.connector.virtual_accelerator.response_delay_ms: 25
```

- `profile.yml` alone then runs the simulator in its container. A host that
  should keep it in process selects the overlay with
  `OSPREY_PROFILE_VARIANT=in-process` in its `.env.variant`.
- When a base or the `hello-world` preset states `serving: in_process`, leave
  that and move the key alone. `profile.yml` alone then runs in process with the
  default delay, 10 ms.
- Spell both keys as `profile.yml` spells its `control_system` keys, dotted or
  nested. The build refuses a mix of the two.
- `control_system.type` stays `virtual_accelerator` wherever the simulator runs
  in process. The build refuses `serving: in_process` beside another type.
- A login file in `tiers/` may state neither `serving` nor `response_delay_ms`.

## It is not known where the simulator runs

The line names the file that is missing or cannot be read. Repair that file, or
put the base where `extends` looks for it, and run `osprey upgrade` again. If
the base cannot be here, find out what it says and state it above the key:

- The simulator runs in process: write
  `control_system.connector.virtual_accelerator.serving: in_process` in the
  file that states the key.
- It runs in its container: delete the key.

## Every build runs the container, or the key is the stand-in's

Delete the key. The step before this one could not, for one of these reasons:

- **Two blocks share it** through a YAML anchor (`&name`, `*name`) or a merge
  (`<<`). If the other block needs the key, write the two blocks out
  separately first.
- **The file is a link or lies in another repository.** Make the change where
  the file lives, commit it there, and update the link or submodule here.

Run `osprey upgrade` again when the list is empty.
