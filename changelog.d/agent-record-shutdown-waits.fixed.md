The agent-record service waits at shutdown for a spool or transcript pass still
running, so it no longer closes its database while that pass is writing.
