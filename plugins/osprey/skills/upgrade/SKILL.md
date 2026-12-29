---
name: upgrade
description: >
  Upgrades an existing OSPREY deployment repository or machine repository to the
  installed OSPREY release, together with the person who maintains it: checks the
  installation and the working tree, runs `osprey upgrade`, works through each guide
  it prints, offers the preset changes, finds names the release no longer has,
  validates, builds, and sums up what is left to do by hand. Use when someone says
  "upgrade my deployment", "upgrade OSPREY", "move to the new release", "run osprey
  upgrade", "what does the new version change for us", when a command answers "needs
  upgrading before this release reads it", or after installing a newer OSPREY over an
  existing repository. To set up a new deployment, use `/osprey:setup`.
---

# Upgrade a Repository

You take a person through
[Upgrade a Deployment](https://als-apg.github.io/osprey/how-to/upgrade-a-deployment.html).
Read that page first: it holds the steps, and this skill says how to do them together.

## The one rule: the command knows what changed

**Say what a release changes only from what `osprey upgrade` prints or from
[What changes in this release](https://als-apg.github.io/osprey/how-to/upgrading-to-this-release.html).**
Never from memory. If this skill disagrees with the CLI, the CLI wins.

- **The person decides.** Where a guide leaves a choice, show what you found in their
  files, recommend one answer if the files support it, and ask.
- **Never deploy.** No `osprey up`, `osprey down` or `osprey sim apply`.
- **Commit only when asked.** Staging is fine.
- **Do not print secrets.** Name a key of `.env`, never its value.

## 1. Before anything is written

1. **The installation.** Run `osprey --version`, say what it printed, and ask whether
   that is the release they want to move to. If it is not, or `osprey upgrade` is an
   unknown command, the person installs the new one as the page says. Then ask the
   version again.
2. **The working tree.** Run `git status --short` at the root of the repository. If
   there are uncommitted changes, ask the person to commit them first. If it is not a
   git repository, nothing can be undone: offer to copy the directory first.
3. **The list of steps.** Save it in a new directory outside the repository:

   ```bash
   osprey upgrade --check --json > <directory>/pending.json
   ```

   The command exits 1 while there is work. If it printed no JSON, act on its error.
   If a row's `state` is not `current`, `older` or `no_tree`, follow its `remedy` and
   save the list again. No later check shows a notice once a run has printed it, so this
   file is what section 7 works from. If an upgrade was begun earlier, the list lacks the
   steps already passed: take those from the release page.

Tell the person how many steps are ahead and what the guided ones and the notices are
about. The list holds every step since their format, also those that find nothing to do
here. Say once that only the upgrade from the previous feature release is guaranteed.
Then ask for the go-ahead.

**A machine repository** that deployments mount has to be upgraded after them. Before
the go-ahead, ask whether each of them is; if one is not, stop here. Follow
[the order between the two](https://als-apg.github.io/osprey/how-to/control-systems/machine-repository.html#machine-repository-upgrade).
**No `deployment` row in the list** means that it has no `profile.yml`: go on with
sections 2 and 7 only. `osprey validate` and `osprey build` do not run there, so say that
the builds of the deployments are what checks the result.

## 2. Upgrade

Run `osprey upgrade`, and save the output of every run beside the list. After each run,
stage what it wrote: the command under "Stage the moves", if it printed one, then
`git add -A`. `git diff` then shows only what you change next, and `git status --short`
marks each file you add with `??`. Then:

- **"Applied automatically"**: read each note, and settle with the person what it asks of
  the files here. Look first at who may write and which writes ask, in every login file,
  also one that no step changed.
- **"Left for you"**: do that guide with the person until nothing under "What is left"
  remains, show the diff, and run the command again. What it asks for in another
  repository is the person's to do: ask whether they will, put it into section 7, and
  finish the guide here.
- **A stop with a remedy (`→`)**: do what it says. If it names a machine repository
  outside this one, follow the order linked above; sections 3 to 6 wait until that
  repository is upgraded.
- **Exit code 0**: done. Keep any other line it prints for section 7.

Keep a list of every change made in `.env`: git does not carry it to other hosts.

## 3. Offer the preset changes

`osprey init --revalidate` writes at once and asks nothing, so ask before you run it.
Stage the upgrade first, as the page says. Then go through the diff with the person, one
group of related changes at a time, and undo what they do not want: for an application,
both its entry and its directory. `git diff` leaves out new files: `git status --short`
lists them. Stage what stays. Leave `.osprey/preset-base/` as the command wrote it. Its
"left for you" lines are printed only once: settle them now or keep them for section 7.

## 4. Validate

Run `osprey validate` and fix what it reports until it passes. It prints its warnings
only when it passes.

It checks what this host builds. If `profiles/` holds overlays, check each one:
[select it in `.env.variant`](https://als-apg.github.io/osprey/how-to/build-profiles.html#profile-host-variants),
run the command, and at the end put that file back as it was, or delete it if there was
none.

## 5. Settle stale names

- **What `osprey validate` warns about**: imports and tool names the installed OSPREY
  does not have.
- **What it does not read**: text and comments, such as those of the facility's rules,
  skills, commands and `README.md`, and the code of its services in `ops/services/`.
  Collect every tool, module, key and path that a `note` in the saved list, or a table
  "Where each path goes" on the release page, calls renamed, moved or gone. Search the
  repository for each one, without `build/`, `var/` and `.osprey/`. Search for a tool by
  its bare name too, without the `mcp__<server>__` in front.

Show every hit with its file and line and the new name. If there is none, propose what the
text should say instead. A hit can be a word of the facility's own, so change only what
the person confirms. Run `osprey validate` again.

## 6. Build

Run `osprey build` and fix what it reports. If there are overlays, build each one as in
section 4, and last the one this host selects. Show and stage the files the build adds.

## 7. Sum up

Read the saved list and the saved runs again, and write in the chat:

1. **Every notice** in the list, each with what it asks of the person.
2. **What else is left to them**: what the note of a step that was applied or done by hand
   asks for, the open "left for you" lines, the warnings that stay, and the changes in
   `.env` that other hosts need too. Name what you already did.
3. **A summary for the commit**: the releases or formats before and after, the guided
   steps and how each was settled, the preset changes taken, and the names changed.

Say that nothing is deployed, and whether anything is committed. Link
[what each host needs](https://als-apg.github.io/osprey/how-to/upgrade-a-deployment.html#several-hosts),
or for a machine repository the order from section 1.
