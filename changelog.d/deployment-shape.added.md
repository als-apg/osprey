A new skill, `/osprey:deployment-shape`, writes an anonymised copy of a
deployment repository's shape: file names, configuration keys and nesting stay,
every value that is not one of OSPREY's own words is replaced, and secret files
are never opened. Maintainers use the copies to test `osprey upgrade` against
real deployments.
