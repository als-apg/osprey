.. _how-to-declare-an-engine:

=========================================
Declare an Engine Your Machine Depends On
=========================================

A machine whose models run on an engine OSPREY does not ship -- a tracking
code, a compiled transport kernel, a facility's own physics package -- declares
that engine's Python packages in ``simulation/engines.yaml``, under the
machine root. ``osprey build`` then installs them into the virtual
accelerator's image, and every engine call, at build time and while serving,
runs inside that image. This page walks through writing the declaration,
keeping a compiled dependency in the tree, what the build and the pipeline do
with it, and what to do when the build refuses it.
:ref:`machine-repository-engine-packages` is the short summary of the same
mechanism; read this page when you are about to write one.

Write ``simulation/engines.yaml``
=================================

The file holds one ``packages:`` list. Each entry names one Python
distribution, in exactly one of three forms:

.. code-block:: yaml
   :caption: facility/simulation/engines.yaml

   packages:
     - path: engines/linac_kernel       # a source directory in the tree
       system:
         build: [gcc, libc6-dev, pkgconf, libgsl-dev]
         run: [libgsl27]
     - path: engines/linac_engine
     - wheel: wheels/eng-1.0-py3-none-any.whl   # a wheel in the tree
     - requirement: pytao==0.4.1        # one exact pin from the package index

``path:``
   A directory inside the machine root holding a ``pyproject.toml`` or
   ``setup.py``. The build turns it into a wheel inside the image's builder
   stage, so its compiler toolchain never reaches the served image.

``wheel:``
   A built ``.whl`` file inside the machine root, installed as it is.

``requirement:``
   One distribution from the package index, pinned exactly with ``==``
   (``pytao==0.4.1``). Ranges, wildcards, URLs and VCS references are refused:
   put such a source in the tree as ``path:`` instead.

Paths are relative to the machine root and may not leave it.

``system.build`` and ``system.run``
-----------------------------------

An entry may name Debian packages, both lists optional:

- ``system.build`` -- installed only in the builder stage that compiles the
  ``path:`` packages, alongside ``build-essential`` and ``python3-dev``, which
  every build gets. Compilers, ``-dev`` headers and ``pkg-config`` go here.
- ``system.run`` -- installed in the served image, before the engine packages.
  The shared libraries a compiled package links against at run time go here
  (``libgsl27`` for a package built against ``libgsl-dev``).

A package that compiles against a library almost always needs the library's
``-dev`` package in ``build`` and its runtime package in ``run``; forgetting
the second builds cleanly and fails when the engine is first imported.

Register the engine
-------------------

At least one declared package must register an engine under the
``osprey_connectors.simulation.engines`` entry-point group; the engine name is
what a model's ``engine:`` names in ``simulation/models.yaml``:

.. code-block:: toml
   :caption: engines/linac_engine/pyproject.toml (excerpt)

   [project.entry-points."osprey_connectors.simulation.engines"]
   linac = "linac_engine"

A package that only supports another one -- the compiled kernel the engine
calls, say -- needs no entry point of its own. Leave the framework's own
distributions (``osprey-framework``, ``osprey-connectors``,
``osprey-facility``) and what the image already carries, such as ``numpy``,
out of ``dependencies``, or pin them no tighter than the image does: a
declaration may add distributions to the image, never change one it carries.

Keep a compiled dependency as a submodule
=========================================

A compiled dependency that lives in a repository of its own is best kept in the
machine repository as a git submodule and declared as a ``path:``:

.. code-block:: bash

   git submodule add <url> engines/linac_kernel
   git commit -m "Pin the linac kernel"

The submodule commit the machine repository records is the source every build
compiles, so moving the dependency is a reviewed commit like any other machine
change. A host or runner that builds the deployment needs the submodule
checked out -- ``git clone --recurse-submodules``, or ``git submodule update
--init --recursive`` in an existing checkout.

Versions from version control
-----------------------------

A package with a static ``version`` in its ``pyproject.toml`` builds under that
version. A package that takes its version from version control (setuptools-scm,
hatch-vcs, or a meson project versioned through setuptools-scm) is versioned
by the build, on the host, with ``git describe`` against the tags of the
repository the package sits in -- the submodule's own, for a submodule -- and
normalised to ``<tag>`` on a tagged commit or ``<tag>.post<distance>``
after it, with no commit hash or date. The image builder sees no VCS metadata;
it is handed that version. Two hosts building the same commit therefore build
the same version, and the image cache holds across them.

When git cannot answer -- no git, a tree outside git, a shallow clone without
the package's tags -- the build uses the package's setuptools-scm
``fallback_version`` with a warning, or refuses naming the package. Build from
a full checkout (``git fetch --tags --unshallow``), or give the package a static
version or a ``fallback_version``.

The one engine runtime: the image
=================================

A declared engine runs in one place: the virtual accelerator's image. OSPREY
never installs a declared package into the Python ``osprey`` itself runs in.
With a declaration in the tree, ``osprey build``:

#. builds the image with the declared packages first -- or pulls it from the
   registry the deployment publishes to, when the image there was built from
   the same declaration -- and refuses an image that does not register every
   declared engine;
#. runs every engine call the build makes (the model description, the
   response check, the fault roster) inside that image;
#. records the image in ``build/engine-packages.json`` beside the render.

``osprey facility`` commands reach the engines in the image the last
``osprey build`` recorded, so build once after a declaration appears or
changes. ``osprey up`` checks the image it is about to start -- including one
named by ``OSPREY_VA_IMAGE`` or ``services.virtual_accelerator.image`` -- and
refuses one that does not carry the declared engines.

A deployment that declares no engine builds exactly as before: nothing here
applies to it.

The ``model_solver`` service
----------------------------

A deployment that declares engines and deploys the virtual accelerator gets
one more service, ``model_solver``. It runs the same image, mounts the render's
simulator view read-only, and answers the model requests of the agent's Python
executor and of applications -- the response matrix of a served model, for
instance -- by solving them on the declared engines. Each request runs in a
child interpreter of its own, at most two at once by default, and is killed
when its deadline passes. No profile declares the service; the build adds it.
Its compose fragment, network and port are in :ref:`compose-model-solver`, its
keys in :ref:`services.model_solver <config-model-solver>`.

Build cost and caching
======================

The first build after a declaration appears is the expensive one: it installs
the build toolchain and every ``system.build`` package, compiles each ``path:``
package, and resolves and installs the new distributions. Expect minutes, not
seconds, for a compiled package.

After that, the image builder's cache does the work. The engine stages read
only the staged declaration and the list of distributions the image carries,
so:

- a rebuild with an unchanged declaration and unchanged sources compiles
  nothing;
- an OSPREY upgrade or dev build that leaves the carried distributions as they
  were reuses the compiled engine layers;
- a change to ``simulation/engines.yaml``, to a declared source directory or
  wheel, or to a carried distribution rebuilds them.

A change to the declaration or to a declared source also reports the build out
of date, like any other machine change. ``osprey build --force-engine-build``
(or ``OSPREY_FORCE_ENGINE_BUILD=1``) builds the image here even where a
registry or prebuilt image would be pulled. A fresh builder each time, such
as a CI runner, reads a shared layer cache through ``OSPREY_BUILD_CACHE_FROM``
(:ref:`deployment-build-cache`).

The 7-day rule
==============

Everything the declaration newly pulls in from the package index -- a
``requirement:`` pin, the dependencies of any declared package, the build
requirements of a ``path:`` package -- must have been uploaded at least seven
days before the commit that last changed ``simulation/engines.yaml``. The
cutoff is that commit's time minus seven days, read from ``git log``, so every
host building the same commit resolves the same releases, and a release
published moments ago cannot slip into the machine's image unreviewed. The
distributions the image already carries are exempt by name: a carried
``numpy`` newer than the cutoff is still the one the engines build against.

A pin released inside the window fails to resolve, and the build output names
the package with no version satisfying it. Pin an earlier release, or wait
until the release is a week old and commit the declaration again, which moves
the cutoff. A wheel you built yourself and put in the tree as ``wheel:`` is
not itself held to the cutoff; what it depends on from the index is.

When git cannot read the declaration's commit -- no git, a shallow clone, a
declaration edited since its last commit -- the cutoff is stamped once per
declaration on the building host and reused by every later build of the same
declaration there. Commit the declaration, and build from a full checkout, to
make the cutoff the same on every host.

What it means for the pipeline
==============================

The ``.gitlab-ci.yml`` that ``osprey scaffold ci`` writes
(:ref:`how-to-deploy-a-facility`) changes when the machine declares engines:

- **validate** -- ``render-build`` now builds the engine image, because
  ``osprey build`` runs the engines in it. The job gets a docker daemon of its
  own, a full clone (``GIT_DEPTH: 0``, so the cutoff and the versions do not
  depend on the fetch depth), submodules checked out recursively when the
  profile names a ``machine:`` repository, and builds from this commit's
  declaration rather than pulling an image. The machine root must live inside
  the deployment repository, where that daemon can see it; ``osprey scaffold
  ci`` refuses one outside it.
- **images** -- with a registry, a separate ``image:virtual_accelerator`` job
  builds the virtual accelerator image again from the layer cache
  ``render-build`` wrote, so nothing is compiled twice, and pushes it under the
  tag the render recorded. The deploy host's ``osprey build`` pulls that tag
  when its declaration digest matches, instead of compiling.

The runner must share ``/certs/client`` with its services for the docker
daemon's TLS. A host that builds nothing (:ref:`deployment-prebuilt-images`)
needs the pushed image: there, a missing image or one built from another
declaration is refused.

Refusals and remedies
=====================

Every refusal names ``simulation/engines.yaml``, the entry and the fix. Before
anything is built, ``osprey facility validate`` and ``osprey build`` refuse:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Refused
     - Remedy
   * - The file is not YAML, has keys other than ``packages:``, or lists no
       entry.
     - Write a non-empty ``packages:`` list, or delete the file to declare
       nothing.
   * - An entry names none, or more than one, of ``path:``, ``wheel:``,
       ``requirement:``, or an unknown key.
     - Give each entry exactly one form and an optional ``system:``.
   * - A ``path:`` or ``wheel:`` that is missing, outside the machine root, or
       a ``path:`` without ``pyproject.toml`` or ``setup.py``.
     - Move the source or wheel inside the tree and name it relative to the
       machine root.
   * - A ``requirement:`` that is not one exact ``==`` pin, or is a URL or VCS
       reference.
     - Pin one index release (``name==1.2.3``), or put the source in the tree
       as ``path:``.
   * - A ``system:`` list holding something that is not a Debian package name.
     - List Debian package names, lowercase (``gfortran``).
   * - Declared packages that register no engine, or an engine name OSPREY
       ships or another declared package already registers.
     - Add the entry point; rename a colliding engine.
   * - A version-control version git cannot read.
     - Build from a full checkout with tags, or give a static or fallback
       version.

While the image builds, the build stops with the tail of the builder's output
and the path of the full log. The usual causes:

- **a compile error** -- often a missing ``system.build`` package; add it;
- **an unresolvable pin** -- a release inside the 7-day window (above), or one
  the site's package index (``PIP_INDEX_URL``) does not hold;
- **"the engine packages would change distributions the image carries"** -- a
  declared package requires another version of something the image carries,
  named as ``carried -> installed``; relax that requirement in the package, or
  pin a release of it that accepts the carried version.

At start, ``osprey up`` refuses an image that does not carry a declared engine
(an ``OSPREY_VA_IMAGE`` pointing at an older image, say). Rebuild with
``osprey build``, or point the override at an image built from this
declaration.

The trust boundary
==================

A machine repository without a declaration holds facts OSPREY reads. With one,
``osprey build`` compiles and runs the repository's code and installs the
system packages it names -- on the deploy host's image builder, on the CI
runner, and in the image every deployment of the machine serves. The engines
run as part of the build and of the simulator, with what those can reach.

The boundary is the machine repository commit the deployment pins. Review a
change to ``simulation/engines.yaml``, to a declared source directory, wheel or
submodule commit, as you would a change to the deployment's own code, before
moving the submodule to it. The 7-day rule narrows what the declaration can
newly pull from the index; it is not a review.
