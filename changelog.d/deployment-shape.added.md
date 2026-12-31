A new skill, `/osprey:deployment-shape`, writes an anonymised copy of a
deployment repository's shape: the structure of its configuration and the names
and words OSPREY itself ships stay, every other name and value is replaced, and
secret files are never opened. Maintainers use the copies to test
`osprey upgrade` against real deployments.
