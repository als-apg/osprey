A stop that reaches the queue-server container while it is still starting is
no longer lost: the queue server gets it as soon as it runs, so the container
stops at once instead of waiting to be killed.
