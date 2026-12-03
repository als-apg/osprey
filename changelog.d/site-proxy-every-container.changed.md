The site proxy a deployment declares in its env chain (`HTTP_PROXY`,
`HTTPS_PROXY`, `NO_PROXY`) now reaches every container `osprey up` starts, not
only the web terminals and the services that read the chain. Each compose
command carries a generated override that sets the three names, under both
spellings, on every service; a `services.<name>.env` list that repeats them can
be deleted. Because every container now honours the proxy, each one's
`NO_PROXY` is the deployment's own list followed by `localhost`, `127.0.0.1`
and the names the deployment's services answer to on the compose network, so
a deployment lists only its site's hosts. `osprey up` also warns about a
lowercase-only proxy name on every deployment, not only one with web terminals.
