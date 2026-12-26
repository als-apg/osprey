**Breaking change:** A login's container image is now built on top of the
deployment's own image. A pipeline that builds the login images itself must
build the deployment's image first and pass it as
`--build-arg OSPREY_DEPLOYMENT_IMAGE=<image>`. `claude_code.cli_version` belongs
in `profile.yml`: `osprey build` refuses it in a login file.

Upgrade entry: deployment/032-target-switch-keys-to-profile, deployment/055-login-image-base
