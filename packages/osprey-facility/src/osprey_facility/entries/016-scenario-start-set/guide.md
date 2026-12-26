# State the start set in the deployment

`start: true` in a scenario put it in the set every simulator starts with, and
`start_on: [va]` or `start_on: [standin]` in that of the simulator or the
stand-in alone. Each deployment now states these sets in its own profile, as one
list for both or as one list each:

```yaml
config:
  simulation.default_scenarios: [warm-morning]
```

```yaml
config:
  simulation.default_scenarios: {va: [warm-morning], standin: [warm-morning, rehearsal]}
```

**Change the profile first.** Nothing is listed once the mark is gone, so a
scenario whose mark you delete without listing it is simply not started.

## How to finish

1. For each scenario that is in the start set, add its name, the file name
   without `.yaml`, to `simulation.default_scenarios` in the profile of each
   deployment that uses this facility and should start with it. Replace a
   `null` or an empty list there.
2. For a scenario marked `start_on` for one simulator, write one list per
   simulator and add its name to that one's. A name from a plain list goes into
   both lists; a simulator without a list starts with no scenario.
3. Do the same for a deployment that mounts this repository as its machine
   repository. It takes no start set from here.
4. Check that the profiles name every scenario you want started. Then delete
   `start` or `start_on` from each listed scenario. A mark listed as not putting
   its scenario in the start set needs no line in a profile.
5. Repair a scenario listed as one that cannot be read, then check the list
   again.
6. When the scenario is a link or lies in another git repository, change it
   there and commit in that repository.
7. Run `osprey upgrade` again.
