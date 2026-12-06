============================
Compose Templates and Images
============================

How each service container is defined and where its image comes from —
authoring ``docker-compose.yml.j2`` templates, taking ownership of a
framework-managed template, and pointing services at mirrored or pinned
images. Declaring a service in the first place is covered on the parent
page: :doc:`index`.

Docker Compose Templates
========================

Each service needs a ``docker-compose.yml.j2`` template in its service
directory. In addition, a **root-level** ``services/docker-compose.yml.j2``
is required to define the shared network (``osprey-network``). Without it,
``osprey build`` and ``osprey up`` will fail.

.. code-block:: text

   services/
   ├── docker-compose.yml.j2          # Required: shared network definition
   └── postgresql/
       └── docker-compose.yml.j2      # Per-service template

Per-service templates have access to the full configuration plus a few
engine-injected values:

.. code-block:: yaml
   :caption: services/postgresql/docker-compose.yml.j2 (excerpt)

   services:
     postgresql:
       container_name: {{ osprey_labels.project_name }}-ariel-postgres
       ports:
         - "{{ deployment.bind_address | default('127.0.0.1') }}:{{ services.postgresql.port_host | default(osprey_ports.postgres, true) }}:5432"
       environment:
         TZ: {{ system.timezone }}
       networks:
         osprey-network:
           aliases:
             - ariel-postgres

The container name starts with the project name because a container name is
global on the host: a fixed name collides when two projects run on one host.
Other containers reach the database through the stable network alias
``ariel-postgres``.

Common access patterns: ``{{services.<name>.<key>}}``,
``{{file_paths.<key>}}``, ``{{system.<key>}}``, ``{{project_root}}``,
``{{deployment.bind_address}}``, ``{{osprey_ports.<slot>}}`` (the port layout
for the deployment's ``port_base``), and ``{{osprey_labels.project_name}}`` /
``project_root`` (injected by the deploy engine).

The build writes ``build/osprey-labels.override.yml`` and passes it to every
compose invocation. It gives every service ``osprey.project.name``,
``com.osprey.repo-id``, ``osprey.project.root`` and ``osprey.config.digest``, so
a template never writes them, and one that does is harmless. A template still
writes two labels itself: ``com.osprey.repo-id: "{{ osprey_labels.repo_id }}"``
on each named volume it declares, because the override labels services, not
volumes, and ``osprey reset`` only removes volumes that carry it; and
``osprey.env.digest`` on a service that reads the env chain.

The engine deliberately injects no deploy timestamp. Everything a template
renders comes from the project's configuration, so building the same project
twice produces the same files — which is what lets you diff a rebuilt
``build/`` directory and see only your own changes. A timestamp would also
make every container look changed to the container runtime on each ``osprey
up``, restarting the whole stack for nothing. If you need to know when a
container was started, ask the runtime: ``docker inspect`` reports it as
``.Created``. Earlier versions of these templates carried an
``osprey.deployed.at`` label; a template you have customized that still sets it
keeps building, and the label just renders empty, but you should drop the line.

What that timestamp was doing by accident, two content-hash labels now do on
purpose. Your service reads its settings from files — the env chain, and the
``config.yml`` mounted into the container — and the container runtime decides
whether to restart a container by comparing the compose document, which names
neither file's *contents*. So editing ``.env`` or running ``osprey set`` would
leave the running container on the values it started with. Each label carries a
hash of one of those files, which turns such an edit into a document change and
restarts exactly the containers that read it. ``osprey up`` sets both variables
for you; they interpolate to empty if you run ``docker compose`` by hand.

The build adds the config digest, ``osprey.config.digest``, to every service
through the labels override. The env digest is the template's own::

      osprey.env.digest: "${OSPREY_ENV_DIGEST:-}"

**A service template you wrote yourself should carry the env digest line if the
service reads the env chain** — without it your service keeps serving its old
env values after a change, with nothing to say so.

Services that run once
----------------------

After ``osprey up -d`` returns, the start checks that every service it started
has a running container, and fails naming each one that has none. A service
that runs once and exits (a migration, a seed, a one-time import) has none by
design, so it says so with a label on its service::

      labels:
        osprey.run-once: must-succeed    # or: may-fail

``must-succeed``
   The service is done when a container of it exited 0. Any other end fails the
   start, naming the service and its exit code.
``may-fail``
   The service is done when a container of it exited, whatever the code. A
   non-zero exit is reported by name and code, and the start succeeds.

A service another one waits on with ``condition:
service_completed_successfully`` is run-once by compose's own declaration and
counts as ``must-succeed``. A service that declares nothing is never taken for
run-once, whatever its restart policy or exit code: a long-running service that
stopped cleanly fails the start like one that crashed. ``osprey status`` shows a
declared service that ended as declared as ``Done``.

The build refuses a value other than these two, a run-once service with
``restart: always`` or ``restart: unless-stopped`` (the runtime would start it
again each time it exits; ``no`` and ``on-failure`` are fine), and ``may-fail``
on a service another one waits on to complete (compose fails the waiting
service when it exits non-zero).

The check sees the moment the start returns. A run-once service still running
then counts as running, and its exit is not seen. If the start must wait for it,
make another service depend on it with ``condition:
service_completed_successfully``.

Service Template Ownership
==========================

The service templates under ``build/services/`` are framework-managed, so
an edit made to one in place is overwritten on the next build. To keep an edit,
claim the template with ``osprey scaffold claim services/<name>``
(:ref:`profile-claim`). The claim moves it to ``ops/services/<name>/``, and the
next build copies it from there.

Overriding Service Images
=========================

Every service image resolves through the same three-layer chain — an
environment variable wins, then a ``config.yml`` key, then the packaged
default — and the two stack-wide axes assemble the default name of an
OSPREY-built image. Every image, the two axes and their precedence are
catalogued in :ref:`config-deployment`.

.. _deployment-image-builds:

When a deploy builds an image
-----------------------------

A service is built on the deploy host only when its rendered compose document
carries a ``build:`` block. Upstream pins never do. The OSPREY-built services
(the event dispatcher, the Bluesky bridge, the Bluesky web panel, the Google
Chat, Nextcloud, Teams and Slack bridges, the qmd sidecar and the virtual
accelerator) each do while they run the image OSPREY builds. A service whose
``services.<name>.image`` names any other image renders without ``build:``, and
that image is pulled and run as named. Where one template renders several
containers off one image (the virtual accelerator and its live stand-in, the
Bluesky lanes), the first of them that runs OSPREY's image carries the build,
and none does when every one names another image.

Which start builds what:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Start
     - What is built
   * - ``osprey up --dev``, with or without ``-d``
     - A build step rebuilds every service with ``build:``, then
       ``up --no-build``.
   * - ``osprey up`` or ``osprey restart`` without ``-d``
     - The same build step, because the ``up`` replaces the ``osprey``
       process.
   * - ``osprey up -d`` without ``--dev``
     - No build step. Compose builds a service's image on ``up`` only when
       that image is not on the host.
   * - A deployment with ``modules.web_terminals.enabled``
     - Starts detached whatever the flag, so only ``--dev`` gives it a build
       step.
   * - ``prebuilt_images: true`` or ``OSPREY_PREBUILT_IMAGES=1``
     - Nothing, on any start (:ref:`deployment-prebuilt-images`).

An ``OSPREY_<SERVICE>_IMAGE`` naming an image other than the one the
``build:`` block produces keeps that service out of every build. The start
reports ``<service> runs <image> (<variable>); not built``, builds the others
in a step of its own even under ``-d``, and starts everything with
``up --no-build``, so an image that is neither on the host nor pullable fails
with compose's own error naming it.

The project image (dispatch worker, ARIEL sync, record archive, history page) has no
``build:`` block. The deploy builds it itself on every start unless the host
is prebuilt or every one of those services it deploys names another image
(``OSPREY_WORKER_IMAGE`` or ``services.<name>.image``).

.. _compose-model-solver:

The model solver runs the virtual accelerator's image
-----------------------------------------------------

A deployment whose machine declares engine packages in
``simulation/engines.yaml`` (:ref:`machine-repository-engine-packages`) and
deploys the virtual accelerator gets one more service, ``model_solver``. The
build writes its ``services.model_solver`` block and template; no profile
declares it, and a deployment that declares no engine renders without it. It
answers the model requests of the agent's Python executor and of applications
(the response matrix of a served model) by solving them on the declared
engines, which are installed in the virtual accelerator's image and nowhere
else.

.. code-block:: yaml
   :caption: build/services/model_solver/docker-compose.yml.j2 (excerpt)

   services:
     model-solver:
       image: ${OSPREY_VA_IMAGE:-{{ va.image | default(osprey_images.va) }}}
       command: ["python", "-u", "-m", "osprey.services.model_solver", "--host", "0.0.0.0", "--port", "{{ solver_port }}", "--render-root", "/"]
       ports:
         - "127.0.0.1:{{ solver_port }}:{{ solver_port }}/tcp"
       volumes:
         - ./build/data:/data:ro

- **Image.** It runs the virtual accelerator's image, elected the way the
  virtual accelerator's first instance elects it: ``OSPREY_VA_IMAGE``, then
  ``services.virtual_accelerator.image``, then the image OSPREY builds. It has
  no image key of its own and no ``build:`` block; the virtual accelerator owns
  that tag and builds it.
- **Network.** The port is published on the host's loopback only. Containers on
  the deployment's network reach it by its compose name, ``model-solver``, on
  the same port; the port is the ``model_solver`` slot of the port layout
  (:ref:`reference-ports`) unless ``services.model_solver.port`` says
  otherwise.
- **Data.** It mounts the render's ``build/data`` read-only, the simulator view
  the virtual accelerator serves, so it answers for exactly the models the
  virtual accelerator serves.

Claim the template (``osprey scaffold claim services/model_solver``) to change
it, as any other.

.. _deployment-one-registry-one-tag:

One registry and one tag for the whole deployment
-------------------------------------------------

The web tier — the landing page and the one containerized terminal per
operator, described in :doc:`/how-to/web-terminal/multi-user/index` — reads its
own keys for the registry and the tag. A profile does not write them: the
build fills them from the two axes, so a deployment states its registry once
and its tag once.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * -
     - A profile states
     - The build fills, where the profile leaves it unstated
   * - Registry
     - ``deploy.registry.url``, in a ``deploy:`` block in registry mode
     - ``images.registry`` and ``registry.url``
   * - Registry, with no ``deploy:`` block
     - ``images.registry``
     - ``registry.url``
   * - Tag
     - ``images.tag``
     - ``modules.web_terminals.image_tag``
   * - The host never builds
     - ``deploy.image_source: registry`` (the block's default)
     - ``modules.web_terminals.image_source`` and ``prebuilt_images: true``

Moving a deployment to another tag is then one edit, to ``images.tag``.

Every filled key is still a key of its own. A profile that states
``registry.url``, ``modules.web_terminals.image_tag``, ``images.registry`` or
``prebuilt_images`` under ``config:`` keeps what it wrote, so a deployment that
pulls its terminals from another registry, or pins them at another tag, says so
with that one key. ``osprey build`` prints each key it filled and the block it
came from.

A registry-mode ``deploy:`` block with no ``images.tag`` pulls every image at
``latest``, the tag the web tier defaults to. ``OSPREY_IMAGE_REGISTRY`` and
``OSPREY_IMAGE_TAG`` move the service images for one shell and do not reach
the web tier, whose keys the build fills from the profile.

``modules.web_terminals.image_source`` (``registry``, the default, or
``local``) is the setting that governs the web-terminal and auth-sidecar
builds; see :ref:`multi-user-registry-images`.

.. _deployment-mirror-channel:

Mirroring every image into one registry
---------------------------------------

A host behind a strict firewall, or with no route to the public internet at
all, needs every image it starts to come from a registry it can reach. There
are four channels to point at that mirror, and a deployment that misses one
fails at ``up`` on the image it forgot:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Images
     - How to point them at your mirror
   * - The OSPREY-built images
     - Set the registry axis once — ``images.registry``, or
       ``OSPREY_IMAGE_REGISTRY`` for a single build.
   * - The upstream pins
     - ``images.base_registry`` (or ``OSPREY_BASE_REGISTRY``) moves every
       Docker Hub pin onto your mirror at once; a ``services.<name>.image`` row
       (or its ``OSPREY_..._IMAGE``) still names one outright. tiled is on
       ghcr.io and needs its row. The agent record's ClickHouse store has no
       variable: the profile's ``agent_record.clickhouse.image`` names it.
   * - The web tier's images, auth sidecar included
     - Nothing more: they follow ``images.registry`` and ``images.tag``.
       ``registry.url`` and ``modules.web_terminals.image_tag`` point them
       somewhere else.
   * - nginx
     - ``images.base_registry`` reaches it too.
       ``modules.web_terminals.nginx_image`` names it outright; **that key
       carries no environment variable**.

.. code-block:: yaml

   # config.yml — all four channels, one mirror
   images:
     registry: registry.example.org/accelerator
     tag: "2026.08.1"
     base_registry: registry.example.org/dockerhub

   services:
     bluesky:
       tiled_image: registry.example.org/mirror/tiled:0.2.18

The web tier needs no line of its own here: the build fills ``registry.url``
and ``modules.web_terminals.image_tag`` from the two axes. A profile with a
registry-mode ``deploy:`` block leaves ``images.registry`` out as well, because
``deploy.registry.url`` already names it.

Copy only the rows for services you actually deploy — the upstream pins for a
service that is not in ``deployed_services`` are never rendered.

Naming the mirror is half the job: the host also has to stop *building*. That
is the switch in :ref:`Deploying Prebuilt Images <deployment-prebuilt-images>`. If your route is a self-built image rather
than a mirror, :doc:`project-image` covers the air-gapped build trio —
``OSPREY_PIP_SPEC`` for an internal package mirror, ``PIP_NO_PROXY`` to exempt
it from the proxy, and ``OSPREY_OFFLINE=1`` to vendor the web assets into the
image.

.. _deployment-prebuilt-images:

Deploying Prebuilt Images
=========================

Some hosts cannot build images at all — no build tooling, no registry in
reach — and run instead on images pulled from a mirror or loaded from a
tarball. There, an image build is not merely slow but impossible. The
top-level ``prebuilt_images`` key turns building off, so the deploy starts the
containers from the tags already on the host:

.. code-block:: yaml

   # config.yml
   prebuilt_images: true

.. code-block:: bash

   # or, for one shell
   OSPREY_PREBUILT_IMAGES=1 osprey up

``1``, ``true``, ``yes`` and ``on`` turn the switch on; ``0``, ``false``,
``no`` and ``off`` turn it off — case does not matter. The variable wins over
the config key in both directions, so ``OSPREY_PREBUILT_IMAGES=0`` forces a
build for one shell even on a host whose ``config.yml`` pins the key. With
neither set, deploys build as they always have.

The switch covers both ways a build can start
(:ref:`deployment-image-builds`):

* A start with a build step of its own (any :ref:`dev mode
  <development-mode>` start, any start without ``-d``) skips it, and a
  ``--dev`` start reports ``skipped image build (prebuilt images)`` where it
  would otherwise have built.
* A detached non-dev start has no build step, but compose would still build a
  service whose compose document carries a ``build:`` block when its image is
  not on the host. The switch passes ``--no-build``, so compose starts what is
  there instead.

**A registry-mode deploy block turns it on.** ``deploy.image_source: registry``
says the host pulls what CI built, so the build writes ``prebuilt_images: true``
into the rendered config beside the web tier's ``image_source``, and nothing on
that host builds. A host that pulls its terminals and still builds its service
images states ``prebuilt_images: false`` under ``config:``, and that value is
kept.

**What the switch does not reach on its own.** It governs compose's implicit
builds only. The web-terminal images and the auth sidecar are built explicitly,
by a different mechanism, and stay governed by
``modules.web_terminals.image_source``. A profile with no ``deploy:`` block
that sets ``prebuilt_images`` by hand therefore also leaves ``image_source`` at
``registry``, its default; one that sets ``image_source: local`` still builds
its terminals.

Nothing checks up front that the tags are really present. A missing one
surfaces as compose's own ``No such image`` error, which names the image to
load or pull.

Together with the mirror settings above, the pull-only shape of a restricted
deployment is a registry-mode ``deploy:`` block, ``images.tag`` and the
upstream mirror. With no ``deploy:`` block it is ``images.registry``,
``images.tag``, the upstream mirror and ``prebuilt_images: true``.

.. _deployment-build-cache:

Sharing a Build Cache
=====================

A host that builds the same images on a fresh builder every time, such as a CI
runner, spends most of each build reinstalling the same Python dependencies.
Two variables give every image build the deploy runs a BuildKit layer cache to
read from and write to:

.. code-block:: bash

   # read the layers another host wrote
   export OSPREY_BUILD_CACHE_FROM='type=registry,ref=registry.example.org/osprey-cache:{key}'
   # and, on the host that keeps the cache current, write them too
   export OSPREY_BUILD_CACHE_TO='type=registry,ref=registry.example.org/osprey-cache:{key},mode=max'

Each value is a ``--cache-from`` / ``--cache-to`` spec as ``docker build``
takes it, with ``{key}`` standing for the image's recipe rather than its
deployment, so two deployments share one cache. The key is ``project`` for the
project image and every web-terminal image (they share the project
Dockerfile), ``auth-sidecar`` for the login sidecar, and a service's build
directory name, such as ``bluesky`` or ``event_dispatcher``, for the rest.

A cache that has never been written is a BuildKit warning, not an error. A cache
whose registry fails to serve one of its layers fails BuildKit's build, so
``osprey up`` builds that image again once without ``OSPREY_BUILD_CACHE_FROM``
and logs a warning; the rebuild is slower, never wrong. Writing
one needs Docker's containerd image store or a ``docker-container`` builder;
the classic overlay2 store refuses ``OSPREY_BUILD_CACHE_TO``. Under Podman
neither variable has any effect. With neither set, deploys build as they always
have.
