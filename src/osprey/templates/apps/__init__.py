"""Content bundles for the shipped presets.

Each subdirectory is a packaged content bundle, named by the preset-side
``app_template:`` key in ``profiles/presets/<preset>.yml`` (a *profile* naming
it is refused — the key never survives resolution). ``osprey init``
materializes the bundle into the deployment repository it creates; that copy
is what every later build reads. What a bundle holds is the content a
deployment needs beside its profile, never configuration:

- ``web/`` (optional) : the web content ``osprey init`` copies to the
  repository's ``web/`` (CANOPY screens, collections and theme, the landing
  page's notices). Copied verbatim; see
  ``tests/templates/test_data_trees_are_not_templates.py``. A bundle without
  one gives the repository no ``web/``. The facility is not bundle content:
  the preset's ``facility:`` names a packaged facility, which init copies to
  the repository's ``facility/``.
- ``agent/mcp_servers/`` (optional) : example MCP server packages seeded into the
  repository's ``agent/mcp_servers/`` directory and launched by the profile's
  ``mcp_servers:`` entries.
- ``agent/context/`` (optional) : the bundle's ``base.md`` for the web
  terminal, replacing the body of the ``web-terminal-base`` instruction piece
  (the shared base text every login's ``CLAUDE.md`` carries).

No bundle renders ``config.yml`` or ``README.md``: every project file renders
from ``templates/project/``, and what a deployment configures is spelled in
full by its profile's ``config:`` block, which the preset writes down.
"""

__all__ = []
