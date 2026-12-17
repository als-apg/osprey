.. _deployment-sizing:

=================
Plan the Hardware
=================

Use this page to size a machine for an OSPREY deployment. What you need depends
on three things: which services you deploy, how many people use the stack at
once, and where the model runs.

.. raw:: html
   :file: ../../_diagrams/deployment-sizing.html

The model host is sized on its own. With a hosted API (Claude through a
provider) it needs no hardware on site. For an open model on your own GPUs, see
:ref:`open-model-hardware`.

Two profiles
============

- **Minimal** — the control assistant, the CANOPY panels, the channel finder
  and system health. Five shared containers.
- **Full** — the ``demo`` preset: minimal plus the ARIEL logbook and its
  database, two search sidecars, the graph store, the archiver, the virtual
  accelerator, the Bluesky stack and the event dispatcher. About twenty shared
  containers.

Rule of thumb
=============

Memory in GiB, with *n* users chatting at the same time and the model hosted
elsewhere:

- **Minimal:** about 0.6 + 2.0 × *n*
- **Full:** about 12 + 2.4 × *n*

Add 3–4 GiB for the operating system and the container runtime.

A user who is signed in but has not asked anything costs about 1 GiB. A
conversation adds 1–1.4 GiB and stays in memory for 30 minutes after its last
turn (``web.chat_idle_timeout_s``). A user can keep up to five conversations
open (``web.chat_max_sessions``), so one very active user can reach about 8 GiB.

CPU matters most when many users start a conversation at once: the first turn
starts the agent and its tool servers, about 25 CPU-seconds. Plan about one
vCPU per user chatting at the same time to keep that first turn under about
30 seconds. Later turns cost little CPU on the OSPREY host.

Disk: the images take about 7 GB (minimal) or 15 GB (full). Keep twice that
free for rebuilds. Data starts near zero and grows with archiver retention and
logbook size.

Starting points
===============

.. list-table::
   :header-rows: 1
   :widths: 34 12 12 14 14

   * - Setup
     - Users
     - vCPU
     - RAM
     - SSD
   * - Trial, minimal profile
     - up to 5
     - 8
     - 16 GB
     - 50 GB
   * - Trial, full profile
     - up to 5
     - 16
     - 32 GB
     - 100 GB
   * - Small team, full profile
     - 10–15
     - 16–24
     - 64 GB
     - 150 GB
   * - Control room, full profile
     - 30–50
     - 48–64
     - 192–256 GB
     - 250 GB

Linux x86-64 hosts, model hosted elsewhere. The logbook database's connection
limit is derived from the number of users, so a large roster needs no manual
setting.

How we measured
===============

In December 2026, on the development version after 2026.11.1, on an arm64
virtual machine with 24 vCPU and 125 GiB, with Claude Haiku as the model. Both profiles were
ramped to 32–48 users chatting at once, until memory reached 85 %. The formulas
above came within about 2 % of the measured totals.

Not covered: long conversations (prompts were short, one or two turns each),
the raw terminal view, and production use by real operators. The numbers vary
with the model, the facility's data and how people use the stack. Treat them as
a starting point and watch the host's memory during the first weeks.
