**Breaking change:** in a container the agent can no longer change
`build/config.yml`, in the administrator's login either, and its `setup_patch`
tool refuses there. Change the deployment's files and rebuild the image. Config
writes no longer leave a backup copy under `var/agent_data/config-backups/`.

Upgrade entry: none (runtime behaviour)
