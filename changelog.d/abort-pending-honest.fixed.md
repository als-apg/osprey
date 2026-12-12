`POST /queue/abort` now waits for the aborted run to end and answers
`abort_pending: true` only when it has not, so the panel and the agent say the
plan may still be running instead of reporting it dropped.
