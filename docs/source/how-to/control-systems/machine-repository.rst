.. _how-to-machine-repository:

========================================================
Serve the Virtual Accelerator from a Machine Repository
========================================================

A machine repository versions the machine facts the simulator is built from
apart from any deployment that drives it. It serves the Virtual Accelerator on
its own, so the machine can be checked and run without an agent, and every
deployment of the same machine mounts the same commit of it.

What goes where
===============

.. code-block:: text

   example-machine/              the machine repository
     profile.yml                 its VA-only setup
     facility/                   the machine facts
       identity.yaml  records/  limits.yaml  imported/<layer>/
       vocabulary/  provenance/  simulation/
       simulation/engines.yaml   the engine packages it declares (optional)

   my-deployment/                a deployment
     profile.yml                 states machine: vendor/example-machine/facility
     vendor/example-machine/     the machine repository, mounted
     facility/
       knowledge/  ariel/  benchmarks/

The machine repository holds every machine fact, including its start set: the
scenarios marked ``start: true`` or ``start_on``, which the simulator
activates when it first comes up. The deployment keeps only what it writes about its own use of the
machine: ``knowledge/``, ``ariel/`` and ``benchmarks/``
(:doc:`/how-to/describe-your-facility`).

The machine's own profile
=========================

The machine repository's ``profile.yml`` serves the Virtual Accelerator and
records it in a stored archive. It runs no agent, so it needs no provider key:

.. literalinclude:: ../../../../tests/fixtures/machine_repository/profile.yml
   :language: yaml
   :caption: profile.yml

``osprey facility import``, ``osprey build`` and ``osprey up`` work there as in
any deployment. Import a new machine there before any deployment mounts it: a
mount needs a machine root that already holds ``identity.yaml``.

Mount it
========

In the deployment, add the repository as a submodule (a nested clone works the
same) and name its facility directory in the root ``profile.yml``:

.. code-block:: bash

   git submodule add <url> vendor/example-machine

.. code-block:: yaml

   machine: vendor/example-machine/facility

``machine:`` resolves against the repository root, and the tree it names is
folded into the profile hash like ``facility/`` (:doc:`/how-to/build-profiles`),
so a new machine commit reports the build out of date.
Only the root ``profile.yml`` states it; every login drives the same
machine. A machine builds to the same facility file standalone and mounted,
except for a measurement kind only the mounting deployment's package registers:
standalone, the kind is deferred with a ``kind-deferred`` warning and the
deployment judges its block (:doc:`/how-to/pyaml/register-a-measurement-kind`).

With ``machine:`` set, ``osprey facility import`` writes into the machine root,
except the knowledge index, which goes under the deployment's
``facility/knowledge/``. Commit the change in the machine repository, then
the new submodule commit in the deployment.

.. _machine-repository-engine-packages:

Engine packages: the machine's own code
=======================================

A machine whose models run on an engine OSPREY does not ship declares that
engine's Python packages in ``simulation/engines.yaml``, under the machine
root. Each entry is a source directory in the tree (``path:``), a wheel in the
tree (``wheel:``) or one exact pin from the package index (``requirement:``),
and may name the Debian packages it needs to compile and to run:

.. code-block:: yaml
   :caption: facility/simulation/engines.yaml

   packages:
     - path: engines/tao              # a source directory in the tree
       system:
         build: [gfortran]
         run: [libgfortran5]
     - requirement: pytao==0.4.1      # one exact pin from the index

The declaration is a machine fact like any other: a mounting deployment needs no
profile edit to use it, and a change to it, or to a declared package's
sources, reports the build out of date. ``osprey build`` installs the declared
packages into the virtual accelerator image and runs every engine call, at
build time and while serving, inside that image; the ``model_solver`` service
answers model requests from it (:ref:`its configuration <config-model-solver>`). The image is the
one engine runtime: OSPREY never installs a declared engine into the Python
``osprey`` itself runs in. ``osprey facility`` commands reach the engines in
the image the last ``osprey build`` recorded, so build once after a declaration
appears or changes.

**A machine repository with a declaration is no longer data-only.** Without one,
the repository holds facts that OSPREY reads. With one, ``osprey build`` compiles
and runs the repository's code and installs the system packages it names, on
the deploy host and in the image every deployment of the machine serves. The
trust boundary is the machine repository commit the deployment pins: review a
change to ``simulation/engines.yaml`` or to a declared source directory as you
would a change to the deployment's own code, before moving the submodule to
it.

``osprey build`` refuses, naming ``simulation/engines.yaml``, the entry and the
fix, a declared path that is missing, not a Python package or outside the
machine root; a requirement that is not one exact ``==`` pin; a declaration
whose packages register no engine; and an engine name that collides with one
OSPREY ships or another declared package registers.

Stops
=====

``osprey facility validate`` and ``osprey build`` stop, naming the path and the
fix, on:

``machine-missing``
   The machine root holds no ``identity.yaml``: the submodule is not
   initialised (``git submodule update --init``), or ``machine:`` names the
   repository top instead of its ``facility``.
``machine-restated``
   The deployment's ``facility/`` holds a file outside ``knowledge/``,
   ``ariel/`` and ``benchmarks/``. Edit the fact in the machine repository and
   remove the deployment's copy.
``profile-invalid``
   ``machine:`` and ``facility/`` overlap; a login file states ``machine:``; or the
   profile states ``simulation.default_scenarios`` beside ``start: true`` or
   ``start_on`` marks or a mounted machine. ``simulation.default_scenarios: null`` cancels a
   preset's value.

.. _machine-repository-upgrade:

Upgrade
=======

A machine repository upgrades itself. Run ``osprey upgrade`` from inside it:
in its own clone, or in the submodule directory of a deployment that mounts it
(``cd vendor/example-machine && osprey upgrade``). It takes the machine's
facility tree to the format the installed OSPREY reads. ``osprey upgrade`` run
in a mounting deployment never writes the machine: it lists the machine's steps
and prints that command.

The machine's facility row is one number that every deployment mounting it
reads (:ref:`reference-versioned-things`), so the machine and its deployments
move in lock-step. When an upgrade raises the machine's format, upgrade OSPREY
in every deployment that mounts the machine repository before the machine
repository changes: an older OSPREY reads a moved machine without the moved
files, and says nothing. After the machine's row rises, ``osprey upgrade``
prints the facility format its deployments need.

#. In each mounting deployment, upgrade OSPREY and run ``osprey upgrade``. It
   upgrades the deployment and leaves the machine as it is; the deployment's
   builds refuse the machine until it moves.
#. In the machine repository, run ``osprey upgrade`` with the same OSPREY, do
   any step it leaves for you (a step that moves files is done with
   ``osprey init --revalidate`` or the commands its guide prints,
   :ref:`profile-root-migration`), and commit.
#. In each deployment, commit the new submodule commit, then run
   ``osprey build``.
