**Breaking change:** no image hands `build/config.yml` to the agent's user,
the admin tier's included, and the agent's `setup_patch` tool refuses inside a
container; change the deployment's files and rebuild the image. Config writes
no longer leave a backup copy under `var/agent_data/config-backups/`.

Upgrade entry: none (runtime behaviour)
