# Name each login's start by hand

`control_system.type` belongs to the deployment and is set in `profile.yml`. A
login file in `tiers/` may only name the target its sessions start on, as
`control_system.target_switch.start`. Each file listed here still sets the
type.

## What to do

Delete the type from the login file. Then, if the login should start somewhere
other than the deployment's default, set its start under `config:`:

```yaml
config:
  control_system.target_switch.start: live
```

| The type was | The start is |
| --- | --- |
| `epics` | `live` |
| `virtual_accelerator` | `va` |
| `standin` | `standin` |

- **The file already sets a start.** Check that it is the one you want and
  delete only the type.
- **The type is not in the table**, for example `mock`. No start stands for it.
  Without a start, the login uses the deployment's default.
- **The type is a nested key.** Delete `type:` under `control_system:`, and
  delete `control_system:` too if nothing else is left in it.
- **The file is a link or lies in another repository.** Make the change where
  the file lives, commit it there, and update the link or submodule here.
- **The file is not valid YAML.** Repair it first.

The start must be a target the deployment configures; the build refuses any
other. The login asks for it when it first opens, through the ordinary target
switch.

Run `osprey upgrade` again when the list is empty.
