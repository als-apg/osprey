"""Settings changes: what a person may ask to change on the settings page, and how.

A proposed change is one typed line against one target. A target is either a
config key — its change fields come from the settings registry
(:meth:`osprey.settings_registry.SettingsRegistry.change_fields`) — or a
*handle* from the fixed table in :mod:`osprey.settings_changes.handles`, for the
rows that are not one config key: a skill, a person's added skill, a channel's
limits entry, a watchdog's switch.

The package imports only the standard library and the settings registry, so
every process that judges a change line can load it.
"""
