**Breaking change:** the browser no longer edits a deployment's settings. The
settings drawer's Config form and Raw YAML editor, its Claude-setup file
editor and hook debug view, ARIEL's settings drawer, and the routes behind them
(`/api/config` on the web terminal and on ARIEL, `/api/claude-setup`) are gone;
change a setting in the profile and rebuild.
The settings drawer's file gallery, with its Behavior, Safety and Config tabs,
Preview and Diff views and the command palette's Settings files rows, is gone
too; the settings page's Assistant detail shows the instruction pieces,
helpers and skills the assistant is given.

Upgrade entry: none (runtime behaviour)
