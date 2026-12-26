# OSPREY

OSPREY runs AI agents on real accelerators. A wrong hardware write can damage
equipment or hurt people. When unsure, take the safe path and ask.

## Design

- Few concepts: plain nouns, one way to do each thing. Delete or reuse before
  adding a name, option or layer.
- Enforce rules in code, not in docstrings. The easy way to use a thing must be
  the correct way.
- Return what the source says, never a guess. If it says two things, return
  both; if it says nothing, return nothing. Do not rank, vote, or put an old or
  default value in its place. A field whose docstring needs "or else" is wrong.
- Judge a design by its end state, not by the work of getting there.
- Before designing or reviewing, read
  `plugins/osprey/skills/design-philosophy/SKILL.md`.

## Work

- Before branching, committing or opening a PR, read
  `plugins/osprey/skills/contribute/SKILL.md`.
- Check with `uv run python scripts/check.py quick`; run `full` before pushing.
- osprey-connectors V1 is frozen. New API goes in `osprey_connectors/v2`, and
  its records subclass `Record`.
