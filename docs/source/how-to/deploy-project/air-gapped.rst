.. _deployment-air-gapped:

=====================
Air-Gapped Deployment
=====================

Use this page to plan a deployment on a network with no route to the public
internet. Everything the build and the running stack would download has to be
staged on the site network first, and the model has to run on site.

.. note::

   Each piece below is in use behind restrictive proxies. A fully air-gapped
   install has not yet been run end to end. Please report what you find.

What to stage
=============

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - What
     - Where it is configured
   * - Container images
     - Mirror every image into one registry the host can reach
       (:ref:`deployment-mirror-channel`).
   * - Python packages
     - A package index mirror, set with ``images.pip_index_url`` (see
       :doc:`project-image`).
   * - The Claude Code CLI
     - The images install the pinned npm package ``@anthropic-ai/claude-code``
       at build time, so the build needs an npm registry mirror, or build the
       images where npm is reachable and load them on site.
   * - Web UI assets
     - Set the top-level ``offline: true`` in ``config.yml`` (build argument
       ``OSPREY_OFFLINE=1``) so JavaScript, CSS and fonts are vendored into
       the image.
   * - Search sidecar models
     - Stage the files and set ``services.qmd.models_dir``
       (:ref:`deployment-qmd-prefetched-models`).
   * - The LLM
     - Serve an open model on site and point a provider at it
       (:doc:`/how-to/llm-providers/run-open-models`). Stage the weights
       from Hugging Face by hand.

Outbound traffic from the agent
===============================

The images set two Claude Code switches, so the agent calls nothing but the
model endpoint:

- ``DISABLE_AUTOUPDATER=1`` — no self-update; the CLI version is pinned at
  build time.
- ``CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`` — no error reports, no
  feature-flag or settings downloads.

OpenTelemetry to the deployment's own agent record is separate and stays on.
