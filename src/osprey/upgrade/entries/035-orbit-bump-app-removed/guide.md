# Remove the orbit bump application

OSPREY no longer ships the orbit bump application. A deployment that turned it
on holds its own copy in `apps/orbit-bump/`. That copy no longer starts, because
OSPREY dropped names it imports. The Bluesky plan `orbit_bump_sweep` stays and
needs no change.

## The question

**Did the facility change its copy, or does somebody rely on it?** Look at the
history: `git log -- apps/orbit-bump`. If it was only added and never edited,
delete it. If it was changed, ask the facility first.

## Remove it

1. Delete `apps/orbit-bump/`.
2. Delete the `orbit-bump` entry under `apps:` in every file listed here, and
   `apps:` itself when nothing is left in it.
3. Search `profile.yml`, `tiers/`, `profiles/` and `agent/` for `orbit-bump` and
   delete what is left, such as `web.panels.orbit-bump`, a permission for
   `mcp__orbit-bump__plan_bump`, or a text that sends the agent to its skill.

## Keep a changed copy

It becomes an application of the facility. Give it a name of its own: rename the
folder and every entry that names it. Then replace what it imports from
`osprey.apps.sdk` that is gone: `closed_orbit_models`, `model_members`,
`Member`, `ModelMembers`, `prewrite_verdict` and `WriteVerdictView`.
Once the upgrade is through, `osprey app check` names each import that is left.

A file that is not valid YAML has to be repaired first. A file in another
repository, or behind a link, is changed where it lives.

Run `osprey upgrade` again when the list is empty.
