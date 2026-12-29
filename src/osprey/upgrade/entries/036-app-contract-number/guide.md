# Declare the contract of each application

An application states the version of the application contract it is written for,
as a key of its `app.yml`:

```yaml
contract: 1
```

The build refuses an `app.yml` without it. Each line printed here names one.

## The question

**Does the application hold to contract 1?** The number is a promise, so check
before you write it.

## What to do

For each application:

1. Search it for the names that are gone from `osprey.apps.sdk`:
   `closed_orbit_models`, `model_members`, `Member`, `ModelMembers`,
   `prewrite_verdict` and `WriteVerdictView`. Replace each one that it uses.
2. Check that it imports nothing of OSPREY but `osprey.apps.sdk`,
   `osprey_facility.kinds` and the public modules of `osprey_connectors`.
3. Run the application's own tests.
4. Add `contract: 1` as a top-level key of `apps/<name>/app.yml`. It is a plain
   number, not `"1"` or `1.0`.

Once the upgrade is through, run `osprey app check`. It names whatever still
breaks the contract.

If an application cannot be fixed now, tell the facility which one and why. Do
not leave the number in place to silence the build: an application nobody uses
is better removed, with its entry under `apps:`.

What contract 1 covers is on the page "The Application Contract" in the
reference part of the documentation.

An application in another repository, or behind a link, is changed where it
lives.

Run `osprey upgrade` again when the list is empty.
