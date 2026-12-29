# Say where this host gets its images

A `deploy:` block that pulls images (`image_source: registry`, the default) now
makes the host pull every image and build none. Before, it pulled only the web
terminals and built OSPREY's own service images, such as `<project>-va`.

Each line of the list names a file, the keys it leaves out, and the builds, when
only some are concerned. A repository has one build for `profile.yml` alone and
one for `profile.yml` with each overlay in `profiles/`.

## A `deploy:` block that pulls images

**Does your pipeline push every image this host runs, OSPREY's own services
included?** The pipeline OSPREY writes pushes only your facility's own service
images. Ask the person who runs it when you are not sure.

Write the keys the line names, and only those, under `config:` in that file.

- **Yes.** The host pulls everything. `images.registry` is the `url` under
  `deploy.registry`:

  ```yaml
  config:
    prebuilt_images: true
    images.registry: registry.example.org/accelerator/demo
    images.tag: latest
  ```

- **No.** The host builds the service images, as before:

  ```yaml
  config:
    prebuilt_images: false
    images.registry: null
    images.tag: null
  ```

## Web terminals that follow `images.tag`

Write the tag the web terminals should use. `latest` keeps what they had:

```yaml
config:
  modules.web_terminals.image_tag: latest
```

You need this key too when you answer Yes with another `images.tag` than
`latest`.

## When it is not that simple

- **An overlay inherits the keys.** Where one builds its images
  (`image_source: local`), or answers the question differently, write its own
  three keys in the overlay.
- **Another file states one of the keys nested**, such as `images: {tag: ...}`.
  Use that spelling here too: a dotted key wins over a nested one, whichever
  file it is in.
- **The file is a link or lies in another repository.** Change it where it
  lives, commit it there, and update the link or submodule here. Or write the
  keys in `profile.yml`.

Run `osprey upgrade` again when the list is empty.
