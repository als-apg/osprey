# Point the pipeline and an outside `data:` at the regrouped root

The root's sources moved under `agent/`, `ops/`, `facility/` and `web/`.
OSPREY never writes `.gitlab-ci.yml`, and it never follows a `data:` value into
another repository, so both are left to you.

## Already done?

When nothing is listed under "What is left", there is nothing to do.

## How to finish

1. **Pipeline lines.** If OSPREY wrote your `.gitlab-ci.yml` and you never
   edited it, run `osprey scaffold ci` again. Otherwise change each listed line
   to the new path. A bare `osprey.service` or `ci-extra.yml` may name the file
   or something else, such as an image or a job. Where it names something
   else, or where a listed path is not one of this repository's, end the line
   with the comment the list shows, `# not <new path>`, and it is no longer
   listed.
2. **A `data:` line naming another repository.** The build now reads
   `facility/`, `web/canopy/` and `web/landing/` of this repository. Copy each
   from the directory `data:` names: `<data>/facility/` to `facility/`,
   `<data>/canopy/` to `web/canopy/`, `<data>/landing/` to `web/landing/`. To
   keep one facility tree for several deployments, leave it in its own
   repository and name it with `machine:` in `profile.yml` instead of copying
   it. Then delete the `data:` line.
3. If `data:` named another directory of this repository, search
   `.gitlab-ci.yml` for that directory's name too; the list cannot know it.
4. Run `osprey upgrade` again.
