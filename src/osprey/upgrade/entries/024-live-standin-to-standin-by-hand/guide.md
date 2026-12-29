# Name the stand-in `standin` by hand

The stand-in simulator beside a live target is called `standin`. The step
before this one renamed `live_standin` wherever the file left no question. Each
file listed here still says `live_standin`.

## The file states both names

The two spell one setting, so only one can stay:

```yaml
virtual_accelerator:
  standin: true
  live_standin: false
```

1. Decide which value the deployment should run with. The older OSPREY read
   `live_standin`.
2. Write it under `standin`. `false` is no value there: to deploy no stand-in,
   delete `standin`, or write `standin: null` when a profile this one extends
   or is laid over switches it on.
3. Delete `live_standin`.

The step left such a file untouched, so rename its other uses too:

| Old | New |
| --- | --- |
| `virtual_accelerator.live_standin` | `virtual_accelerator.standin` |
| `connector: live_standin` | `connector: standin` |
| `control_system.type: live_standin` | `control_system.type: standin` |
| `control_system.connector.live_standin` | `control_system.connector.standin` |
| `services.live_standin` | `services.standin` |

Do not carry a `serving` key into `control_system.connector.standin`: the
stand-in always runs in its container.

## The file is a link or lies in another repository

Make the change where the file lives, commit it there, and update the link or
submodule here.

## The file is not valid YAML

Repair it first, then rename what it still says.
