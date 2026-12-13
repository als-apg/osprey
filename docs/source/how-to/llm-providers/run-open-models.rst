.. _how-to-run-open-models:

Run Open & Local Models
=======================

Use this guide to run the OSPREY agent on **open-weight and locally hostable
models**. It shows how to route such a model, which open models are known to
work, and how to benchmark one yourself. OSPREY runs Claude Code as its agent
harness, and the model behind it is a configuration choice.

Two independent axes
--------------------

- **The agent harness** (the program that drives the model through tool calls) is
  Claude Code, the one harness OSPREY ships. Its code sits in one adapter package
  (:ref:`extending-agent-harness`).
- **The model** is a configuration choice. Any endpoint OSPREY can reach — remote
  or self-hosted — is set in configuration, not in code.

Hosted or on site
-----------------

A hosted model (Claude through a provider) needs no hardware and is the most
capable option today. An open model on your own GPUs keeps every prompt on the
site network and works without internet access, at the cost of the GPUs and a
less capable model. How much model you can run is set by your GPU memory; see
:ref:`open-model-hardware`.

How open models are routed
--------------------------

Open models are most often served behind an **OpenAI-compatible** API — that is
how `CBORG <https://cborg.lbl.gov/>`__, `Ollama <https://ollama.com/>`__, and
`vLLM <https://vllm.ai/>`__ all expose them — so OSPREY reaches them through the
local ``Anthropic ↔ OpenAI`` translation proxy it starts for any OpenAI-protocol
provider. How that translation works, and the routing every provider follows
(:ref:`diagram <provider-routing-diagram>`), are in :doc:`configure-providers`.

CBORG needs one extra step. The built-in ``cborg`` provider uses CBORG's
Anthropic-compatible endpoint, which serves the **Claude** models. Those go
direct, with no proxy. CBORG's *open* models live on its OpenAI-compatible
side. To run one, add your own provider entry that points there; it then goes
through the translation proxy like any other OpenAI endpoint.

Add the entry in ``providers.yml``, beside the deployment's ``profile.yml``:

.. code-block:: yaml

   providers:
     cborg-open:
       api_key: ${CBORG_OPEN_API_KEY}
       base_url: https://api.cborg.lbl.gov/v1   # keep the /v1
       default_model: gpt-oss-120b
       models:
         - gpt-oss-120b

and in ``profile.yml``:

.. code-block:: yaml

   provider: cborg-open

The entry names ``gpt-oss-120b`` as its default, so the profile needs no
``model:``. The provider serves no Claude models, so the build prints one line
saying Claude Code's haiku, sonnet and opus aliases point at ``gpt-oss-120b``.

A provider you add yourself takes its key from ``<NAME>_API_KEY``, with the
name uppercased and dashes turned to underscores. So ``cborg-open`` reads
``CBORG_OPEN_API_KEY``. Put ``CBORG_OPEN_API_KEY=<your CBORG key>`` in the
repo's ``.env``. The same CBORG key serves both entries.

Any model ID from CBORG's catalogue works in the ``models`` list. The provider
list and the keys behind it are in :doc:`configure-providers`.

Serve a model yourself
----------------------

The packaged ``vllm`` provider is keyless and points at
``http://localhost:8000/v1``. Set ``VLLM_BASE_URL`` for a server elsewhere.

For one 80 GB GPU, ``Qwen/Qwen4-35B-A3B-FP8`` is the strongest open model we
know of that fits (December 2026). It needs a recent vLLM nightly build and
about 20 GB of host RAM beside the GPU:

.. code-block:: bash

   vllm serve Qwen/Qwen4-35B-A3B-FP8 \
     --served-model-name qwen4-35b \
     --max-model-len 262144 \
     --kv-cache-dtype fp8 \
     --enable-prefix-caching \
     --enable-auto-tool-choice \
     --tool-call-parser qwen4 \
     --reasoning-parser qwen4 \
     --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'

The tool-call parser is what lets the agent call tools; without it the model
answers in plain text. In the project's ``providers.yml``, list ``qwen4-35b``
under the ``vllm`` entry's ``models``; in ``profile.yml``, set
``provider: vllm`` and ``model: qwen4-35b``.

Which models are known to work
------------------------------

These open families were verified to complete the **full OSPREY end-to-end
suite**. For an agentic system, "runs" means sustaining a multi-step
tool-calling loop across that suite, not just emitting plausible text.

- ``gpt-oss`` (20B and 120B)
- ``gemma`` (``gemma-4``)
- ``cborg-coder``
- ``qwen-3`` / ``qwen-3-coder``

This set was chosen from the open models **available on the CBORG provider** — it
reflects CBORG's catalogue at benchmark time, not an exhaustive survey of open
models. Capability varies widely across the set.

``Qwen4-35B-A3B-FP8``, self-hosted with vLLM on one GPU, also completes the
full suite; its pass rates are under :ref:`Benchmark results <open-model-benchmark-results>`.

.. _open-model-hardware:

Hardware for an open model
--------------------------

The GPU's memory holds the model weights and the context of every open
conversation. Its memory bandwidth sets how fast tokens come out. Measured with
``Qwen4-35B-A3B-FP8`` and the ``vllm serve`` command above on one GPU, December
2026. The weights take 37 GiB; the rest holds context.

=================================  ======================  ======================
\                                  H100 PCIe 80 GB         H200 NVL 141 GB
=================================  ======================  ======================
Context room after the weights     2.6M tokens, about ten  6.5M tokens, about 25
                                   conversations at 262K   conversations at 262K
1 user, 30K prompt                 1.0 s, 255 tokens/s     0.7 s, 380 tokens/s
4 users at once, per user          150 tokens/s            145 tokens/s
16 users at once, per user         47 tokens/s             55 tokens/s
16 users, slowest first token      16 s                    11 s
First token, 128K / 256K prompt    4.5 s / 9.4 s           3.1 s / 6.6 s
=================================  ======================  ======================

The larger card mostly buys room for more users. Speed per user is
similar once several users share a card.

A Mac with Apple silicon can run the same model for one person trying it out
(about 40 tokens/s on an M3 Ultra, but 15 s to the first token of a 30K prompt).
It is not a shared host: with four users the first token takes minutes.

For comparison, Claude models through a hosted gateway (first-token times
include a long-distance network round trip):

=================  =================  ===============================
Model              Tokens per second  First token, short / 30K prompt
=================  =================  ===============================
Claude Haiku 5.5   about 185          0.8–1.6 s / 3.2 s
Claude Sonnet 5.5  about 118          0.6–0.8 s / 1.7 s
Claude Opus 5.5    about 102          2.5–3.1 s / 4.0 s
Claude Fable 5.2   about 96           about 2.1 s / 4.1 s
=================  =================  ===============================

A local model can be faster per token than a hosted one. How long a task takes
also depends on how many turns the model needs to get it right, which is where
the larger hosted models gain back time.

Benchmark it yourself
---------------------

.. note::

   The benchmark covers an initial set of storage-ring tasks; it is not a complete
   assessment of open or frontier models with OSPREY. Further Tier 2 tasks and
   other facility types, such as free-electron lasers, are planned, and
   :doc:`contributions </contributing/index>` are welcome.

OSPREY ships the benchmark toolchain under
``scripts/benchmark/`` (see its `README
<https://github.com/als-apg/osprey/blob/main/scripts/benchmark/README.md>`_): it runs the agentic tests of
``tests/e2e/`` — those where the model under test drives the agent — across a
matrix of models and renders a per-test dashboard. The
whole run is declared in one file, ``scripts/benchmark/matrix.yaml`` — each row
names a ``provider`` and a model ``id``; the launcher resolves credentials,
derives the route (proxy for OpenAI-protocol models, direct for Anthropic),
wires the judge, and runs one isolated worker per (model, seed) cell. Adding a
model — or a self-hosted ``vllm`` server — is a config edit, not a script edit.
An LLM judge, ``claude-haiku-5-5`` on the ``als-apg`` provider, grades the answers.
Each test's ``agentic`` marker gives its tier and a plain-words description; the
dashboard scores each test on its first attempt, without reruns:

.. list-table::
   :header-rows: 1
   :widths: 18 46 36

   * - Tier
     - What it covers
     - What the dashboard shows
   * - 1 · basic
     - The stack works, the model calls the right tools, a simple workflow goes through.
     - Median time and tokens per task; all green expected.
   * - 2 · benchmark
     - Harder tasks a capable model may still miss.
     - Each test's first-attempt result per seed.

.. include:: agentic-tests.rst.inc

.. code-block:: bash

   # see the resolved plan without running anything
   scripts/benchmark/matrix.py --dry-run

   # one model (substring filter), serially
   scripts/benchmark/matrix.py --only gpt-oss-20b --parallel 1

   # a smoke run: only the tests a pytest -k expression selects
   scripts/benchmark/matrix.py --only gpt-oss-20b --select vacuum_burst --results-dir results-smoke

   # the whole grid, then render the dashboard
   scripts/benchmark/build_board_images.sh   # the images a full run needs, once per revision
   scripts/benchmark/matrix.py --parallel 4
   scripts/benchmark/matrix_dashboard.py --results-dir results --out dashboard.html

.. _open-model-benchmark-results:

.. admonition:: Benchmark results
   :class: important

   ``Qwen4-35B-A3B-FP8``, served with the ``vllm serve`` command above on one
   H200, three seeds, December 2026: Tier 1 passed 82 of 84 runs (98%), Tier 2
   passed 48 of 48. The two misses were the same test, channel-finder
   delegation, where the model guessed a device name. A typical query took
   13 s and 3 turns. Results for other models will follow the next full run.

.. seealso::

   - :doc:`configure-providers` — providers, the translation proxy, model selection.
   - `scripts/benchmark/README.md
     <https://github.com/als-apg/osprey/blob/main/scripts/benchmark/README.md>`_
     — the full benchmark contract.
