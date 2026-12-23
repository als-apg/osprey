"""The settings page's server model: what the running render holds, read-only.

:mod:`.render_reader` reads the render into typed facts; the page's payloads are
built from those facts and the settings registry, never from the deployment's
source tree.
"""
