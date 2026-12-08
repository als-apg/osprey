A running Bluesky plan's `points_per_s` and `remaining_s` are now measured from
its first point, so the plan's set-up no longer inflates the time it reports
left, and both are absent until the run has three points.
