A login's container image is now built on top of the deployment's own image
and adds only its render, so the framework, Claude Code and the deployment's
packages are stored once per build however many logins there are, with or
without a shared build cache. A pipeline that builds the login images itself
must build the deployment's image first and pass it as
`--build-arg OSPREY_DEPLOYMENT_IMAGE=<image>`. A login can no longer pin its own
`claude_code.cli_version`: `osprey build` refuses one that differs from the
deployment's.
