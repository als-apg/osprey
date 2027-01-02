With `bluesky.queue_autostart: true`, a restart of the Bluesky bridge no longer
runs the plans in a queue that a Stop, an Abort or a failed plan left stopped.
It arms only an empty queue on a queue server that has just started, so plans
that were queued when the whole stack restarted now wait for **Start**. It no
longer arms a queue server that the facility runs itself (`bluesky.external`):
press **Start** once to arm that one.
