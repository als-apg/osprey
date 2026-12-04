.. _multi-user-requests:

===========================
Receive and Answer Requests
===========================

A person in a signed-in web terminal files a **request** when they need
something only the people who run the deployment can change: a channel's
limits, a published panel, a tier, a Python package, an agent answer that was
wrong. The logins that may edit the deployment, the **receivers**, see it in
their terminal and answer it. This page is for the people who run the
deployment: who receives, the host command, the config keys, the tracker
mirror and how long the record keeps a request.

Requests are on in every deployment whose terminals sit behind a login, until
``requests.enabled`` turns them off. A
terminal with no signed-in person (no roster, a roster without a login, a
shared card) shows no **Requests** row, and chat bridges and dispatched jobs
cannot file or receive.

.. _multi-user-requests-receivers:

Who receives requests
=====================

Every signed-in person can file, read-only tiers included. A person receives
requests while their tier may edit the deployment: it opens at least one of
the agent's setup tool, the Config panel or the scaffold gallery's writes
(:doc:`tiers`). Every receiver sees every request and may answer any of them.

The rules at the edges:

- **Nobody restricts editing.** Where no tier takes the edit rights away,
  every person is a receiver.
- **The tier is decided at sign-in.** A login whose tier comes from single
  sign-on (:ref:`multi-user-role-from-sso`) has no tier at build time. It files
  and reads its own requests, and never receives.
- **No receiver on the roster.** The form tells the sender that nobody in this
  deployment can answer from a terminal, and records the request anyway. Answer
  it with the host command. The same holds when every editing login has its
  tier decided at sign-in.
- **No receiver signed in.** The request waits.
- **A shared card** has no person behind it. It shows no Requests row, and
  nothing it writes counts as a request.

``osprey build`` works out each login's standing from the roster and the tier
files, so a roster or tier change takes effect after ``osprey build`` and
``osprey up``. The record judges each answer by the standing its author held
when the answer arrived, so a later change never alters a past answer. A
login that stops being a receiver keeps its own requests and the Notices, and
nothing else.

In the demo preset ``carol`` (admin) receives; ``alice`` and ``bob`` file.

Who reads requests
------------------

In a terminal, a request and its thread are read by its sender and by the
receivers, and a Notice by every person. ``history: all`` on the history
page (:ref:`multi-user-history-page`) does not widen this: a person who is
not a receiver reads only their own requests and the Notices.

The host command reads every request. A named reader
(:ref:`agent-record-readers`) whose ``kinds`` include ``request`` reads the
entries as it reads any kind. A Problem filed from the New request form
carries the session context its sender attached, and receivers read it; the
form says so before it sends.

Answer from the host
====================

``osprey requests`` reads and answers requests from the deploy host
(:ref:`cli-osprey-requests`):

.. code-block:: bash

   osprey requests list --state waiting
   osprey requests show sp:alice:3f2a9c1e
   osprey requests decline sp:alice:3f2a9c1e --reason "Use the test lane"
   osprey requests notice "Beam studies Tuesday" --text "No writes 08:00-16:00."

The host has a receiver's rights. Its answers follow the same rules as a
receiver's in the terminal: a decline needs a reason, ``live`` follows an
acceptance, and when two answers meet the first one stands. The sender sees
the answer marked as given on the host.

Accepting a request changes nothing in the deployment. Edit the limits file,
accept the CANOPY screen or change the tier with the usual tools, then mark
the request live.

.. _multi-user-requests-config:

Config keys
===========

Three keys, all optional, under ``config:`` in ``profile.yml``. No preset
spells them.

.. list-table::
   :header-rows: 1
   :widths: 30 14 56

   * - Key
     - Default
     - Meaning
   * - ``requests.enabled``
     - ``true``
     - The one switch. ``false`` removes the Requests row and the agent's
       filing tool, and the host command refuses to run. A value that is not ``true`` or ``false`` is
       logged and read as ``true``.
   * - ``requests.mirror.tracker``
     - unset
     - The tracker each request is copied to: a GitHub repository spelled
       ``owner/name``, or a GitLab project's ``https://`` URL (gitlab.com or
       self-hosted). Unset, nothing is mirrored and no outbound call is made.
       A malformed value is logged and read as unset.
   * - ``requests.mirror.token_env``
     - unset
     - The name of the environment variable that holds the tracker's token.
       The token itself is never written into config.

.. code-block:: yaml

   # profile.yml, under config:
   config:
     requests.mirror.tracker: https://git.example-facility.org/controls/requests
     requests.mirror.token_env: REQUESTS_TRACKER_TOKEN

The mirror is not the Feedback tracker (``web.feedback.*``): see
:ref:`feedback-trackers`.

.. _multi-user-requests-mirror:

Mirror requests to a tracker
============================

The mirror is a one-way copy. The agent record stays the only place a request
lives; a comment or a close on the tracker does not reach OSPREY.

**What is posted.** Each new request opens one item, titled
``[<kind>] <title>``. Its body holds the request's text, its kind, the
sender's login, when it was filed, where it was filed from, every fact sent
with it (a channel and the attempted value, a panel, a refused tool and its
reason) and the request's id. When the request is accepted, marked live,
declined, withdrawn or closed, the outcome is added to the item as a note,
with who gave it, when and the reason. Thread replies are not posted.
Problems filed from the New request form or through Feedback, and requests
a scenario seeded, are never mirrored. The sender's form names the tracker before sending, and the request
shows the item's link once it is posted.

**Use a private tracker.** An item carries logins and machine facts.

**Turn it on.** Set both keys above, export the token under the variable's
name (``REQUESTS_TRACKER_TOKEN`` in the example) in the shell that runs
``osprey up``, and run ``osprey up``. It copies the token into
``.env.agent-record.mirror-token`` at the repo root, mode 0600, which only the
agent-record service reads. With the tracker set and no token in the shell,
``osprey up`` warns ``requests are not mirrored: no token in
REQUESTS_TRACKER_TOKEN in this shell; export it and run `osprey up` again``
and starts without the mirror. Start refuses while a file every terminal or
dispatch worker reads (the env chain or ``.env.users``) sets the variable.

The record service posts once a minute. It uses the deployment's proxy and CA
bundle variables.

**A failed post.** A tracker that refuses or cannot be reached never fails the
request: it is recorded and answered as usual, and the post is retried on the
next pass. ``osprey requests list`` marks the request ``mirror failed``, and
``osprey requests show`` prints the reason on its ``Mirror`` line, for
example
``failed: git.example-facility.org/controls/requests refused the token (HTTP 401)``. The reason never holds the
token or the tracker's response. A failure that repeats the last one is not
recorded again.

How long a request is kept
==========================

The record removes entries past ``agent_record.retention_days``
(:ref:`agent-record-retention`), but a request is kept as a whole: its entries
stay while it is waiting or accepted, however old they are, and leave together
once it closed more than ``retention_days`` ago. A request closes when it is
declined, withdrawn or marked live, and a Notice when it is withdrawn or 30
days after it was posted. A Problem's session context stays as long as its
request. The archive keeps every day as before.

The agent files only after the person confirms
==============================================

The agent can file a request for the person in its session with its
``request_file`` tool. Every call asks the person first, whatever the
session's approval settings, and a run with no person present cannot file.
The tool files one request; it cannot answer one or post a Notice.

The confirmation guards the tool, not the record. The agent runs in the
login's container as the same user, so it can write what the login can write,
as it can for every kind of record entry. A request line it wrote directly
would be recorded as the login's. What it cannot do is give itself a
standing: who may answer is the standing the build wrote for the login, and
the record ignores anything the line says about it.

Seed requests in a scenario
===========================

A facility scenario can carry requests people filed before it starts, in any
state and with their threads (``requests`` in :doc:`/reference/configuration/scenario-files`).
On a deployment's first start the default scenarios' requests are written as
if each person had sent them. A later ``osprey up`` and ``osprey sim apply``
add none. The demo facility's ``demo-history`` scenario seeds waiting and
answered requests from ``alice`` and ``bob`` into ``carol``'s list. A seeded
request is marked ``seeded`` in ``osprey requests list``.
