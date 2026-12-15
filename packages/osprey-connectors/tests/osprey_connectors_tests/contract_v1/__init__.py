"""The V1 public contract of ``osprey_connectors``, pinned through public names only.

Every file in this package obeys one rule, which ``test_public_only.py`` holds
them to: it imports, patches and names only public connector names (no
``_``-prefixed segment anywhere in an ``osprey_connectors`` dotted path or name),
never patches ``osprey_connectors.config.get_config_value`` or any other
connectors function, and never overrides a ``_``-prefixed method of a connectors
class. Writes are armed the way a user arms them (``deployment.py``): a config
file, an agent-data root, a login, and the person's switch gesture.

These tests are the contract a later implementation must keep: run frozen
against later code, a test here that fails is a V1 behaviour that changed.
"""
