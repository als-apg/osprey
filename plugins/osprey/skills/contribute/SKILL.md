---
name: contribute
description: >
  Guides a contributor through the OSPREY GitHub Flow contribution journey from
  a working-tree change to a merged PR on main. Use when someone says "I want
  to contribute X to osprey", "help me commit/push this", "prep this branch
  for a PR", "open a PR", "my CI is failing on this branch", "rebase onto
  main", or wants help following the contributing workflow. Auto-detects
  whether they have push access to als-apg/osprey or are contributing from a
  fork. Composes with /osprey:pre-commit and /osprey:release, and with the
  external commit-organize skill when it is installed — invoke this whenever
  someone is contributing code to OSPREY, even if they haven't named the
  workflow explicitly.
allowed-tools: Read, Glob, Grep, Bash, Edit
---

# OSPREY Contribution Workflow

This skill walks a contributor from "I have a change" to "merged on main." It
is the connective tissue of OSPREY's GitHub Flow — branch off `main`, work,
validate, PR, merge — wrapping the existing scripts and skills you already
have so the contributor doesn't have to remember every gate.

The skill enters at whichever phase fits the contributor's current state. Run
**Phase 0: Orient** first; the orient step decides where to pick up.

## Out of Scope

| For | Use |
| --- | --- |
| Splitting a messy working tree into clean, atomic commits | `commit-organize` (optional, external) |
| Just running pre-commit checks without the full journey | `/osprey:pre-commit` |
| Cutting a release / tagging a version | `/osprey:release` |
| Designing a new feature or capability | `feature-dev` / brainstorming |

## Two Contributor Modes

OSPREY uses GitHub Flow with a single long-lived `main` branch. There are two
modes; detect which one applies on first run by inspecting `git remote -v`:

- **Internal mode** — `origin` points to `als-apg/osprey`. Contributor has push
  access. Flow: `branch off main → push branch to origin → PR → self-merge
  after green CI`.
- **Fork mode** — `origin` is a personal fork; another remote (typically
  `upstream`) points to `als-apg/osprey`. Flow: `branch off latest
  upstream/main → push branch to origin (the fork) → PR upstream → maintainer
  merges`.

If neither remote points to `als-apg/osprey`, ask the contributor. If `origin`
appears to be a fork but no upstream is configured, offer:

```bash
git remote add upstream https://github.com/als-apg/osprey.git
```

Mode detection is cheap; just re-detect each session rather than persisting.

---

## Phase 0: Orient

Before changing anything, gather the lay of the land. Run these in parallel:

```bash
git status --short
git rev-parse --abbrev-ref HEAD
git remote -v
git fetch origin main --quiet && \
  git rev-list --left-right --count HEAD...origin/main
```

Decide where to enter:

| Observed state | Enter at |
| --- | --- |
| Uncommitted changes on `main` | Phase 1 (branch first, then commit) |
| Uncommitted changes on a topic branch | Phase 3 (commit) |
| Clean tree, topic branch, commits not pushed | Phase 4 (push) |
| Branch pushed, no PR yet | Phase 5 (open PR) |
| PR open with failing or pending CI | Phase 6 (watch and iterate) |
| PR green, internal mode | Phase 7 (merge) |
| Detached HEAD, mid-rebase, or conflicts | Resolve before proceeding |

Tell the contributor what you observed and which phase you're entering.

---

## Phase 1: Branch

> **Hard block: refuse to commit while on `main`.** Branch protection rejects
> direct pushes anyway, but failing locally saves the round-trip and the
> "rejected" error after the contributor has already typed the commit message.

1. Sync local `main` against the canonical remote:

   ```bash
   # internal mode
   git checkout main && git pull --ff-only origin main

   # fork mode
   git fetch upstream && git checkout main && git merge --ff-only upstream/main
   ```

2. Suggest a branch name from the change description and validate against the
   prefix convention from `CONTRIBUTING.md`:

   - `feature/<short-kebab>` — new functionality
   - `fix/<short-kebab>` — bug fixes
   - `docs/<short-kebab>` — documentation only
   - `refactor/<short-kebab>` — internal restructuring
   - `test/<short-kebab>` — tests only

   If the proposed name doesn't match a prefix, **warn** and suggest an
   alternative. Accept the contributor's choice on insist — these are
   conventions, not invariants.

3. Create the branch:

   ```bash
   git checkout -b <name>
   ```

4. If pre-commit hooks aren't installed in this clone, offer to install them
   once. Idempotent and safe on every fresh clone:

   ```bash
   pre-commit install
   ```

## Phase 2: Work

The contributor edits code; the skill is mostly absent. Reminders:

- **Add a changelog fragment as you go**, not at the end. One file per change
  under a directory the changelog gate covers
  (`uv run python scripts/changelog_fragments.py check --base origin/main`
  names them in every verdict), in `changelog.d/`, named
  `<name>.<type>.md` — user-visible work gets a real type, work users never see
  gets `internal`. Use the issue number as the name when there is one —
  `745.fixed.md`, where the leading number becomes the `(#745)` reference in
  the released entry, so never start a name with a date and do not write
  `(#745)` in the body yourself (the check rejects a repeated reference).
  Otherwise use a short slug (`gate.fixed.md`). The
  seven types, as example filenames: `745.added.md`, `745.changed.md`,
  `745.deprecated.md`, `745.removed.md`, `745.fixed.md`, `745.security.md`,
  `745.internal.md` — `internal` is for work users never see. The body is the
  bullet's text: one or two user-facing sentences, without the leading `- `.
  Never add entries to `CHANGELOG.md` by hand — the release fold owns that
  file. `changelog.d/README.md` has the full rules.
- **Ask whether the change is breaking.** What a deployment of the last release
  did and no longer does, or does differently, is a breaking change. A changed
  default or meaning counts, and no check finds it. For example:
  - The raw terminal is off unless a login states `web.terminal: true`; it was
    on.
  - `osprey sim apply` without `--target` changes one simulator; it changed
    both.
  - A plan that writes without `"writes": True` is refused; it ran.

  The fragment starts with `**Breaking change:**` and names the upgrade entry,
  or one of the accepted reasons for having none. "Shipping a format change" in
  `docs/source/reference/contracts/versioned-things.rst` says how to write an
  entry and test it.
- **osprey-connectors V1 is frozen.** From osprey-connectors 2026.12.4, the
  V1 contract release, the public API of `osprey_connectors` stays as
  released: every public module, name and class member, their signatures and
  what they do. A module or name with a `_`-prefixed part in its path is
  private and free to change. A change to the public API is a stated
  exception, accepted by the connectors owner: list it in
  `scripts/check_connectors_v1_freeze.py` (`ACCEPTED_NAMES`,
  `ACCEPTED_REMOVALS`, `ACCEPTED_CHANGES` or `ACCEPTED_UNSEEN_CHANGES`) with a
  one-line reason. The `connectors-v1-freeze` check compares the public API
  with the `osprey-connectors-v2026.12.4` tag and fails on any departure not
  listed there. A failing test under
  `packages/osprey-connectors/tests/osprey_connectors_tests/contract_v1/`
  means the change breaks V1: fix the change, never the test. The
  `connectors-v1-contract` CI lane runs those tests as the tag has them, so an
  edit to them here does not pass it. When an accepted exception retires what
  a contract test pins, list that test under
  `[tool.osprey-connectors.compat.retired-contract-tests]` in the package's
  `pyproject.toml` with its reason.
- Keep the change focused. If the working tree starts to span unrelated
  concerns (e.g., "fix bug X" plus an unrelated refactor), suggest invoking
  the external `commit-organize` skill, if installed, to split it before
  committing.

## Phase 3: Commit

> **Hard block: run `uv run python scripts/check.py quick` before the commit.**
> Catches formatting drift and broken imports before they enter history.
> Fixing a polluted commit later is much more expensive than failing fast.

1. Show `git status` and `git diff --stat` so the contributor sees exactly
   what's about to land.
2. Stage surgically — list specific paths rather than `git add -A`. Blanket
   adds occasionally sweep up `.env`, scratch files, or large binaries.
3. Run `uv run python scripts/check.py quick`. On failure, surface the output,
   suggest the minimal fix, re-run. Don't commit until clean.
4. Compose a conventional commit message:

   ```
   type(scope): summary

   Optional body. Explain *why*, not *what* — the diff already shows what.
   ```

   Where `type ∈ {feat, fix, docs, refactor, test, chore, ci, build, perf}`.
   Subject ≤ 70 chars, imperative mood ("add", not "added"), no trailing
   period. Separate the subject from the body with a blank line, and wrap the
   body at 72 columns so `git log` stays readable in a narrow terminal.

   The conventions come from Tim Pope, [A Note About Git Commit
   Messages](https://tbaggery.com/2008/04/19/a-note-about-git-commit-messages.html),
   and Chris Beams, [How to Write a Git Commit
   Message](https://cbea.ms/git-commit/).

   **Soft prompt**: if the contributor's preferred message doesn't match the
   conventional form, propose a rewrite once. Accept their version on insist.

5. **Soft prompt — changelog fragment**: the check judges the committed
   range and, with `--worktree`, staged and unstaged changes too, so run it
   before committing:
   `uv run python scripts/changelog_fragments.py check --base origin/main --worktree`.
   When it reports a missing fragment, ask whether the branch needs one and
   stage it. Pure internal work takes an `internal` fragment. Don't block
   here; CI is the gate.

6. Commit, then `git log -1 --stat` so the contributor sees what was recorded.

## Phase 4: Push

> **Hard block: run `uv run python scripts/check.py full` before the push.** CI
> minutes are shared and PR dashboards get noisy when obviously-broken
> branches sit waiting for triage. Pushing only what would have passed CI
> respects everyone's time.

1. Confirm the push target. Topic branches always go to the contributor's
   personal remote, never to `upstream`:

   - Internal mode → `origin` (which is `als-apg/osprey`).
   - Fork mode → `origin` (which is the contributor's fork).

2. Run `uv run python scripts/check.py full`. On failure, surface output,
   suggest the minimal fix, ask the contributor to amend or add a follow-up
   commit.

3. Push with upstream tracking the first time. Confirm before — this is the
   first visible-to-others state-change in the journey:

   ```bash
   git push -u origin <branch>
   ```

## Phase 5: Open the PR

> **Hard block: run `uv run python scripts/check.py quick --changed origin/main`
> before `gh pr create`.** Catches drift from `main` that surfaces only at merge
> time. Cheaper to find now than after CI burns minutes on the PR.

1. Compose the PR title and body:

   - **Title** — short (≤70 chars), conventional-style summary of the branch
     theme. If there's only one commit, that subject line is usually right.
   - **Body** — pull from the commit messages and the fragments in
     `changelog.d/`. Sections:
     - `## Summary` — 1-3 bullets, *why* this change.
     - `## Changes` — what landed, breaking changes first with their upgrade
       entries.
     - `## Test plan` — bulleted checklist of how this was validated.
     - `## Related issues` — if any.

2. Show the contributor the draft. They can edit before it goes out.

3. Open against `als-apg/osprey:main`:

   ```bash
   # internal mode
   gh pr create --base main --head <branch>

   # fork mode (gh handles the cross-repo head spec)
   gh pr create --repo als-apg/osprey
   ```

4. Print the PR URL and remind the contributor that CI will start running.

## Phase 6: Watch CI and Iterate

```bash
gh pr checks --watch
```

When checks complete:

- **All green** → Phase 7.
- **No rows** — `gh pr checks` printing nothing means the checks could not be
  seen (not yet registered, or the call failed), not that they passed. That is
  UNKNOWN: re-poll, or re-query with an explicit selector (`gh pr checks
  <pr-number>`); do not advance to the green branch on it.
- **Failures** — fetch the failed run's logs, summarize the root cause, suggest
  a minimal fix. The contributor edits, re-stage, re-commit (or `git commit
  --amend` if the broken commit is the tip and not yet pulled by anyone else).
  Push again. Loop.
- **Stale checks** because `main` moved — rebase:

  ```bash
  git fetch origin main && git rebase origin/main
  git push --force-with-lease
  ```

  Always `--force-with-lease`, never plain `--force` — the lease prevents
  clobbering work someone else might have pushed to your branch in the
  meantime. Walk through any conflicts manually; do not force-push past a
  conflict the contributor hasn't reviewed.

`pre-commit.ci` runs as a required check and may auto-fix style by pushing a
commit to your branch. If you see "pre-commit.ci - autofix" land, just
`git pull --rebase` before the next push.

## Phase 7: Merge

**Internal mode** — when CI is green:

```bash
gh pr merge --merge --delete-branch
```

Linear history is not enforced, so `--merge`, `--rebase`, and `--squash` are
all accepted; pick `--merge` unless the branch is a single commit.
`--delete-branch` because long-lived branches aren't the model.

**Fork mode** — comment on the PR and ping a maintainer; merging is theirs to
do. The maintainer will use the same `--merge --delete-branch` from their
side.

After merge, sync local:

```bash
git checkout main && git pull --ff-only origin main
```

The journey ends here. The next change starts again at Phase 0.

---

## Confirmation Pattern

Before any state-changing operation — `git commit`, `git push`, `gh pr create`,
`gh pr merge` — show the contributor exactly what's about to happen and ask
them to proceed. Reads (`status`, `diff`, `fetch`, `log`) don't need
confirmation.

The point is: every visible-to-others action has a deliberate moment where the
contributor sees what's about to ship and can stop it.

## Branch-Protection Reality Check

A few facts about OSPREY's `main` branch protection that shape behaviour here:

- **Both required status checks must pass** before merge: `pre-commit.ci - pr`
  and `All CI Checks Passed`, the aggregate job every CI lane feeds. There is
  no admin bypass; `enforce_admins` is on. If a required check is genuinely wrong (a
  flaky runner, a broken matrix), fix it forward — don't try to bypass.
- **Linear history is not enforced** — a PR may land as a merge commit or a
  rebase. Rebases of a pushed branch still use `--force-with-lease`.
- **Direct push to `main` is rejected.** This skill never tries; the hard
  block in Phase 1 mirrors the server-side rule so the contributor fails
  locally instead of after typing a commit message.
- **PR approvals are not required** (`required_approving_review_count: 0`),
  so internal-mode contributors can self-merge once CI is green. Fork-mode
  contributors still need a maintainer to merge.

If the contributor hits an unexpected branch-protection error, surface the
GitHub message verbatim; the skill should not pretend the rules are looser
than they are.
