=========
Contracts
=========

A contract is the shape two sides agree on: the JSON a service returns, the
parameters a tool takes, the behaviour every implementation of an interface has
to honour. These pages are what you read when you consume one of those shapes
or write something new against it -- a CI job that parses a health report, a
connector for a control system OSPREY does not ship, a script that loads a
channel database. For the day-to-day work of configuring any of it, the how-to
guides are the better starting point.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: The ``osprey health --json`` Contract
      :link: health-json
      :link-type: doc
      :shadow: md

      The exact shape of the JSON document ``osprey health --json`` writes, the
      exit codes that go with it, and how to consume both from a CI job.

   .. grid-item-card:: Connector Contracts
      :link: connectors
      :link-type: doc
      :shadow: md

      What every connector must implement at its edges: how large array values
      come back, how a write reports whether it took effect and which safety
      gates it passes first, and the archiver's historical-data contract.

   .. grid-item-card:: Partial Answers
      :link: partial-answers
      :link-type: doc
      :shadow: md

      How a tool asked for several things says what it did not answer: the
      ``missing`` map, the ``nothing_answered`` error, and the tools that
      carry them.

   .. grid-item-card:: Python Executor Contract
      :link: python-executor
      :link-type: doc
      :shadow: md

      The ``execute`` and ``execute_file`` MCP tool parameters, the JSON a
      successful run returns, and how a failing one reports itself.

   .. grid-item-card:: ARIEL Contracts
      :link: ariel
      :link-type: doc
      :shadow: md

      The MCP tools that reach the logbook search service, the structure of a
      search result, the capabilities endpoint the web interface reads, and the
      database schema every entry is stored in.

   .. grid-item-card:: Channel Finder Contracts
      :link: channel-finder
      :link-type: doc
      :shadow: md

      The JSON schema each channel database pipeline expects, the
      ``config.yml`` keys that select a pipeline and point it at its database,
      and how the active pipeline is served to the agent as one
      ``channel-finder`` MCP server.

   .. grid-item-card:: Facility Graph Contracts
      :link: facility-graph
      :link-type: doc
      :shadow: md

      What the facility graph stores, how its names are spelled, and what each
      of the four ``graph`` MCP tools returns.

   .. grid-item-card:: The ``facility.json`` Contract
      :link: facility-json
      :link-type: doc
      :shadow: md

      The versioned document the build writes: its header, what counts as a
      breaking change, which versions a reader accepts, and what is enforced
      today.

   .. grid-item-card:: Facility Kinds Contract
      :link: facility-kinds
      :link-type: doc
      :shadow: md

      What a package declares to register a measurement kind, what the build
      judges and writes for it, and the signal roles, engine record words and
      scenario stops a kind leans on.

   .. grid-item-card:: The Application Contract
      :link: app-contract
      :link-type: doc
      :shadow: md

      The number an app declares in ``app.yml``: what it covers, the rule for
      raising it, the refusal, and the history of numbers.

   .. grid-item-card:: Everything OSPREY Versions
      :link: versioned-things
      :link-type: doc
      :shadow: md

      Every number OSPREY versions in one table: where it is set, what reads
      it, what a mismatch does, and the format stamp ``osprey upgrade --check``
      compares.

   .. grid-item-card:: Bridge Dispatch Payload
      :link: bridge-dispatch
      :link-type: doc
      :shadow: md

      The JSON body a chat bridge fires at the dispatcher: the conversation so
      far, the message being replied to, the attached and replayed files, and
      the notes that account for what did not fit.

   .. grid-item-card:: Guarded Run Contract
      :link: guarded-run
      :link-type: doc
      :shadow: md

      Which tools hold the run lock, where it lives, what a second run is
      told, and what a stopped run leaves.

   .. grid-item-card:: Audit Trail Contract
      :link: audit-trail
      :link-type: doc
      :shadow: md

      How each safety decision lands in the agent record and its archive, the
      fields of every entry, who can read them, and what the trail does not
      promise.

   .. grid-item-card:: Watchdog Contract
      :link: watchdog
      :link-type: doc
      :shadow: md

      The session hold record and where it lives, the routes and frames of the
      flag dialog, where the hold refuses a write, and what a verdict's audit
      entry holds.

   .. grid-item-card:: Dock Engine Contract
      :link: dock-engine
      :link-type: doc
      :shadow: md

      The dock engine the web terminal vendors from CANOPY's screen runtime,
      the server's copy of its layout rules, and how the copies are pinned.

.. toctree::
   :hidden:

   health-json
   connectors
   partial-answers
   python-executor
   ariel
   channel-finder
   facility-graph
   facility-json
   facility-kinds
   app-contract
   versioned-things
   guarded-run
   audit-trail
   watchdog
   bridge-dispatch
   dock-engine
