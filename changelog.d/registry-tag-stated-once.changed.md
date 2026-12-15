**Behaviour change:** a `deploy:` block in registry mode now makes the whole
host pull-only. It names the registry of the service images as well as of the
web terminals, pulls them at `images.tag` (`latest` when the profile states
none), and turns the host's image builds off. Before, such a host pulled its
web terminals and still built its service images; state
`prebuilt_images: false` under `config:` to keep a host building them.

A deployment also states its registry and its image tag once: the web tier's
`registry.url` and `modules.web_terminals.image_tag` follow `images.registry`
and `images.tag`, with or without a `deploy:` block. A key the profile still
states under `config:` keeps its value.
