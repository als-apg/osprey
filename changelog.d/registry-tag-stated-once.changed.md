**Breaking change:** a `deploy:` block in registry mode now makes the host pull
every image, at `images.tag`, and build none; before, it pulled only the web
terminals. To keep building the service images, state `prebuilt_images: false`,
`images.registry: null` and `images.tag: null` under `config:`. With or without
a `deploy:` block, the web terminals' `registry.url` and
`modules.web_terminals.image_tag` follow `images.registry` and `images.tag`
unless the profile states them.

Upgrade entry: deployment/050-images-in-registry-mode
