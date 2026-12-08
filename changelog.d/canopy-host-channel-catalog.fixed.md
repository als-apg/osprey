A web terminal run on the host (`osprey web`, the tutorial's way) gives CANOPY
the channel list `osprey build` staged in the project. It was told the path a
web container mounts the list at, which does not exist on the host, so the
panel had no channel suggestions and the agent's channel-name check was
reported as skipped.
