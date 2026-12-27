How-To Guides
=============

Task-oriented guides that walk you through common OSPREY operations step by step.
Each guide focuses on a single goal and assumes you already have a working OSPREY installation.
The sections follow the natural journey: build and deploy a project, operate the
agent day to day, describe the facility and serve it to the agent, then connect
the tools around it.

Build & deploy
--------------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Build a Deployment
      :link: deploy-a-facility
      :link-type: doc

      The end-to-end walkthrough: one deployment repo from ``osprey init``
      through the CI scaffolding to a running four-service stack.

   .. grid-item-card:: Build Profiles
      :link: build-profiles
      :link-type: doc

      Build a facility-specific assistant from a profile you own — convention
      directories, taking ownership of framework artifacts, tiers, apps, and secrets.

   .. grid-item-card:: Container Deployment
      :link: deploy-project/index
      :link-type: doc

      The service stack behind a running project — compose templates, networking,
      the environment chain, and the agent's own container image.

   .. grid-item-card:: LLM Providers
      :link: llm-providers/index
      :link-type: doc

      Pick the provider that drives the OSPREY agent and name the model it
      runs, including open-weight and self-hosted models behind the
      translation proxy.

   .. grid-item-card:: Upgrade a Deployment
      :link: upgrade-a-deployment
      :link-type: doc

      Bring a deployment repository to a new OSPREY release, from installing
      the release to committing the result.

Operate
-------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Agent Interfaces
      :link: agent-interfaces/index
      :link-type: doc

      The CLI agent, event-driven dispatch, external MCP servers, and chat
      bridges — the four ways to reach the agent.

   .. grid-item-card:: CANOPY Screens
      :link: canopy/index
      :link-type: doc

      The control room's displays in the web terminal: use them, log them,
      bring in the Phoebus and EDM displays you have, author and share
      screens, and set CANOPY up.

   .. grid-item-card:: Control Systems
      :link: control-systems/index
      :link-type: doc

      Connectors for your control system, the virtual accelerator to rehearse
      on, switching to the live machine, and what the agent may not touch.

   .. grid-item-card:: Health and Monitoring
      :link: health-and-monitoring/index
      :link-type: doc

      Is it up, and what is it doing — facility health checks you can extend,
      plus the agent record of what the agent was asked and did.

   .. grid-item-card:: Safety Watchdogs
      :link: safety-watchdogs
      :link-type: doc

      Have facility-written checks judge each operator prompt, hold the agent's
      writes when one flags it, and ask the operator to stop or continue.

   .. grid-item-card:: Web Terminal
      :link: web-terminal/index
      :link-type: doc

      The browser cockpit for the OSPREY agent — launching and theming it,
      adding your own side panels, reporting problems from inside it, and
      serving a whole team from one host.

Facility
--------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: ARIEL Logbook Search
      :link: ariel/index
      :link-type: doc

      Search over facility electronic logbooks with keyword and
      semantic retrieval modes, plus multi-step reasoning delegated to the
      OSPREY agent.

   .. grid-item-card:: Use the Channel Finder
      :link: use-channel-finder
      :link-type: doc

      Search, filter, and explore control system channels using the Channel Finder
      service and its web interface, including the control system's own
      directory of every channel and the fleet of servers behind them.

   .. grid-item-card:: Describe Your Facility
      :link: describe-your-facility
      :link-type: doc

      The source tree under ``facility/`` — records, layers and
      importers, fixes, limits, behaviours, models and measurement — that every
      facility service is built from.

   .. grid-item-card:: Facility Knowledge
      :link: facility-knowledge/index
      :link-type: doc

      The Open Knowledge Format bundle, the facility graph, facility rules, and
      the search sidecar that serves all of it to the agent on demand.

Integrations
------------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Bluesky Integration
      :link: bluesky/index
      :link-type: doc

      Run measurement plans through a durable queue — compose with the OSPREY
      agent, review, start and stop in the BLUESKY panel, and add plans
      of your own.

   .. grid-item-card:: Build Your Own OSPREY Apps
      :link: apps/index
      :link-type: doc

      A panel for the operator and tools for the agent over one backend:
      what an app is and how to make one.

   .. grid-item-card:: Python Accelerator Middle Layer
      :link: pyaml/index
      :link-type: doc

      pyAML on the OSPREY connector: measure orbit, dispersion, tune and
      chromaticity responses through the agent, and add measurement kinds
      of your own.

   .. grid-item-card:: Optimizer
      :link: optimizer/index
      :link-type: doc

      Machine tuning with an online optimizer: you or the agent compose a
      run, a person approves it, and it searches inside the ranges you set.

.. toctree::
   :hidden:
   :caption: Build & deploy

   deploy-a-facility
   build-profiles
   deploy-project/index
   llm-providers/index
   upgrade-a-deployment
   upgrading-to-this-release

.. toctree::
   :hidden:
   :caption: Operate

   agent-interfaces/index
   canopy/index
   control-systems/index
   health-and-monitoring/index
   Safety Watchdogs <safety-watchdogs>
   web-terminal/index

.. toctree::
   :hidden:
   :caption: Facility

   ARIEL Logbook Search <ariel/index>
   Channel Finder <use-channel-finder>
   Describe Your Facility <describe-your-facility>
   facility-knowledge/index

.. toctree::
   :hidden:
   :caption: Integrations

   bluesky/index
   OSPREY Apps <apps/index>
   pyaml/index
   Optimizer <optimizer/index>
