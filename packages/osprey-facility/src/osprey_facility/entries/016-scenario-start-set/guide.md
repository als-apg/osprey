# State the start set in the deployment

`start: true` in a scenario put it in the set the simulator starts with. Each
deployment now states that set in its own profile:

```yaml
config:
  simulation.default_scenarios: [warm-morning]
```

A facility can serve several deployments, each with a start set of its own, so
which of them should start with a scenario is yours to say. `start: false`
started nothing, and the step `scenario-servers-and-selections` deleted it where
it could edit the file.

**Change the profile first.** Nothing is listed once the mark is gone, so a
scenario whose mark you delete without listing it is simply not started.

## Already done?

When nothing is listed under "What is left", there is nothing to do here. Check
that `simulation.default_scenarios` names every scenario you want started.

## How to finish

1. For each scenario that is in the start set, add its name, the file name
   without `.yaml`, to `simulation.default_scenarios` in the profile of each
   deployment that uses this facility and should start with it. Replace a
   `null` or an empty list there. To give the simulator and the stand-in their
   own sets, write `{va: [...], standin: [...]}`.
2. Do the same for a deployment that mounts this repository as its machine
   repository. It takes no start set from here.
3. Delete `start` from the scenario. A `start` listed as not putting the
   scenario in the start set is deleted alone.
4. When the scenario is a link or lies in another git repository, change it
   there and commit in that repository.
5. Run `osprey upgrade` again.
