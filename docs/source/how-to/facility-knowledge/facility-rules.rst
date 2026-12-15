.. _how-to-facility-rules:

==============
Facility Rules
==============

The always-in-context tier of :doc:`Facility Knowledge <index>`
is the set of Markdown rules the build places in the agent's instructions
(``CLAUDE.md``, and the helpers and skills that need them). They are in the
agent's context from the start of every session. Several of them carry facility-specific operating
context.

To change a rule, see `Changing a rule`_.


What the ``demo`` preset ships
===========================================

.. list-table::
   :header-rows: 1
   :widths: 34 51 15

   * - Rule
     - Holds
     - Facility-specific
   * - ``facility.md``
     - The operator's guidance, a pointer to the on-demand knowledge tools, and
       where to read the identity and the facts the build generates
       (``data/facility_facts.md``).
     - Yes
   * - ``control-system-safety.md``
     - Which control protocol the deployment's connector speaks (EPICS Channel
       Access, DOOCS, Tango, OPC UA) and the required ``osprey.runtime`` write path.
     - Yes
   * - ``timezone.md``
     - The facility timezone used to interpret timestamps.
     - Yes
   * - ``safety.md``
     - Channel-write safety, tool confinement, and data-integrity rules.
     - Customizable
   * - ``error-handling.md``
     - Error taxonomy and response protocol for tool failures.
     - Customizable
   * - ``artifacts.md``, ``workflows.md``
     - Generic operating rules — artifact reuse, and task
       planning/delegation.
     - No

``timezone.md`` is generated only when ``system.timezone`` is set.

A rule file of the deployment's own, ``agent/rules/<name>.md``, is placed without
being listed. Its frontmatter may set ``audience``, ``read``, ``description``
and ``logins``; a ``paths`` key, or any other, is refused by ``osprey build``.


Test IOC port isolation
=======================

``test-ioc-safety`` is a packaged skill; no profile selects it. The agent
opens it before it starts, stops or configures a test IOC, wherever the
deployment's connector speaks Channel Access: an EPICS machine, the served
virtual accelerator, the live stand-in. Under any other connector the agent is
not given it.

The skill exists because EPICS Channel Access broadcasts on UDP by default. A
``softIoc`` started with no port configuration binds to UDP 5064 (server) and
5065 (beacon) and beacons to the broadcast address — where every real IOC on the
network sees it. A test PV whose name collides with a production PV can then
route a read to the wrong value, or a write to real hardware. The skill tells the
agent to refuse any test-IOC action that does not satisfy all six of:

#. CAS ports outside the 5064–5076 production range (default ``59064``/``59065``).
#. **Both** ``EPICS_CAS_SERVER_PORT`` and ``EPICS_CAS_BEACON_PORT`` set —
   setting one leaves the other on its default.
#. Every CA client overriding ``EPICS_CA_SERVER_PORT``, stated each time the
   agent hands over a test PV.
#. Every test PV carrying the test prefix (default ``OSPREY:TEST:``) — the last
   line of defense if the ports somehow fail to isolate.
#. ``softIoc`` launched only through a startup script that exports the ports
   first, never bare at a shell prompt.
#. DB files within the EPICS parser's limits — DESC fields at most 39 ASCII
   characters, no multibyte characters, and no ``$(...)`` even inside comments.

The skill carries the startup-script pattern, the client-side environment, a
pre-flight validation snippet, and the shutdown sequence, so the agent has a
concrete correct procedure rather than a prohibition alone.


Changing a rule
===============

**Edit the Markdown in your repository.** Each rule the agent reads is built
into the instructions under ``build/``, and ``build/`` is disposable, so edit
the copy in your repo:

* **The facility description is yours.** Edit ``agent/rules/facility.md`` in your
  repo. ``osprey init`` writes it there, and every build places its text in
  the instructions; no list in ``profile.yml`` names it.
* **The framework-generated rules are re-rendered.** ``osprey build`` writes
  them again from the framework. To keep an edit to one of those, claim it
  into the profile first with ``osprey scaffold claim rules/safety``
  (:ref:`profile-claim`).
* **A rule of your own** is a new file in ``agent/rules/``, placed for every
  login unless its frontmatter says otherwise
  (:ref:`profile-instruction-text`).

From a web terminal, the assistant can draft a change to an instruction text
with its ``draft_setting_change`` tool; the admin answers it under **Incoming
change requests** and an accepted change reaches the repository through a pull
request (:ref:`web-terminal-text-change-requests`). The settings page has no
screen for the assistant's texts yet; it arrives in epic phase 7. Until then a
text change is drafted by the assistant and answered under **Incoming change
requests**.

Answer provenance (verify-first)
================================

Beyond the facility rules, the agent's *answer posture* is set by the
``identity`` instruction text, which every session reads, the main session and
every helper alike. It tells the agent to answer **verify-first**:

* For a factual question it queries the appropriate tool or source first, and
  leads with that result, naming the source.
* Anything it cannot back with a tool is flagged plainly and up front. It never
  leads confidently with a buried caveat, and never follows an answer with an
  optional offer to verify.
* A multi-tool or research answer closes with an explicit provenance summary:
  the sources it used and a brief confidence/scope note. Single reads stay
  terse.

A repo that holds its own ``agent/rules/identity.md`` (claimed with ``osprey
scaffold claim rules/identity``) builds that copy in place of OSPREY's text, so
a later change to the bundled wording does **not** reach it; every ``osprey
build`` then reports that the copy is based on an older OSPREY text. Compare the
copy with the framework text and merge by hand, or delete the copy and rebuild to
take OSPREY's wording again.


.. seealso::

   :doc:`index`
      How the always-in-context rules relate to the on-demand OKF bundle.

   :doc:`../build-profiles`
      How a build profile carries its own rules into a generated project.
