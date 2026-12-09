A login's container image is now built on top of the deployment's own image
and adds only the files its render changed; every other file of its context is
a link into the deployment's. A build with ten logins stores the shared layers
once instead of once per login. A pipeline that builds the login images itself
must build the deployment's image first and pass it as
`--build-arg OSPREY_DEPLOYMENT_IMAGE=<image>`. A login can no longer pin its own
`claude_code.cli_version`: `osprey build` refuses one that differs from the
deployment's.
