The Bluesky tools `queue_add`, `queue_start` and `queue_remove` list the plan lanes
the deployment has as the only values of `lane`, and refuse any other value, such as
a control target name, with `unknown_bluesky_lane` before anything else runs.
