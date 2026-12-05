.. _reference-audit-trail:

====================
Audit Trail Contract
====================

Every safety-relevant decision a deployment makes is one ``audit`` entry in
the agent record. The process that decided appends it to its own identity's
spool, ``var/spool/<identity>/``. The ``agent-record`` service takes it in
from there. The entry's ``surface`` field names the surface that decided. The
trail has two halves: the record, which keeps every entry for
``agent_record.retention_days``, and the archive, which keeps each closed day
for good, exported as ``var/archive/<day>/agent_record/entries.parquet``
(:doc:`/how-to/health-and-monitoring/agent-record`). This page is the shape of
that trail --- which surface files a decision, what each field holds, who can
read it, and what the trail does not promise. For the policy that produces
most of the refusals, see :ref:`the protected set <config-protected-set>`. For
the per-target write posture that refuses control-system writes see
:ref:`web-terminal-session-posture`.

Both halves are durable by construction: ``osprey build`` re-renders
``build/`` wholesale and never touches ``var/``. A plain ``osprey reset`` keeps
the audit files written before the agent record (``var/audit``), the agent
record and ``var/archive``. ``osprey reset --purge-audit`` removes:

- ``var/audit``
- the agent record on either backend, with the ClickHouse backend's data volume
- the spool feeding it
- the record's exports in the archive (``var/archive/<day>/agent_record/``)

It also appends an ``agent_record_purged`` line to each of those days'
manifests. It keeps the rest of ``var/archive``: the artifact and Bluesky
copies and the manifests themselves.

.. _audit-trail-files:

Entries, by surface
===================

The identity is whoever was acting. So on a multi-user deployment, each
person's entries are written from their own spool, and the record files them
under that person (:ref:`how it is resolved <audit-trail-identity-ladder>`).
The ``surface`` is the layer that decided, so a gallery refusal and a config
refusal never share one.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - ``surface``
     - What it records
   * - ``http_config``
     - The settings drawer's Config tab --- ``PATCH`` and ``PUT`` on
       ``/api/config`` --- refusing protected keys in ``config.yml``, whether
       set, deleted, or reshaped by a whole-document replace
   * - ``setup_patch``
     - The ``setup_patch`` MCP tool the agent calls directly, refusing
       protected keys in the file it was pointed at
   * - ``claude_setup``
     - The Claude-setup file API (``/api/claude-setup``), which edits files
       under ``.claude/``, refusing reserved paths on both saving an existing
       file and creating a new one
   * - ``scaffold_gallery``
     - The artifact galleries in the settings drawer (Behavior, Safety, Memory,
       Config), refusing reserved paths across all six of their write and
       delete operations
   * - ``scaffold_restore``
     - The startup restore that puts durably-saved artifact bodies back,
       refusing store records that name a reserved path
   * - ``executor``
     - Python runs a safety layer refused --- see
       :ref:`python-executor-protected-paths`
   * - ``<server>``
     - Tool calls on an OSPREY MCP server, allowed and refused alike, on a
       surface named for the server: ``osprey_workspace``, ``python``,
       ``bluesky``. A server that was never told its name records on ``mcp``
   * - ``hook_writes_check``, ``hook_approval``,
       ``hook_limits``, ``hook_memory_guard``,
       ``hook_edit_guard``, ``hook_plan_mode``
     - What the safety hooks denied, and what they put in front of a person
   * - ``hook_code_review``
     - What the code review decided on a notebook edit --- see
       :ref:`architecture-safety-chain-code-review`
   * - ``http_mutation``, ``web_auth``
     - Requests that changed something through a web API, and the 401s and 403s
       the login check itself refused
   * - ``jupyter_lab``
     - Control-target and write-posture gestures made from the bar on the
       JupyterLab page, which names no session --- the control context belongs
       to the deployment, so the line joins on the deployment and the moment
       rather than on an actor
   * - ``notebook_kernel``
     - Control-system writes a notebook cell was refused --- a write posture, a
       limit, a target that moved while the cell ran
   * - ``command_write``
     - Each command batch a guarded run fired under its lock, and each it was
       refused, with the commands in ``detail`` --- see
       :ref:`reference-guarded-run`
   * - ``canopy``
     - Each CANOPY panel write and each panel write refused, under the person
       who clicked --- see :ref:`architecture-safety-chain-panel-write`. Its
       ``detail`` holds the value sent: see :ref:`audit-trail-payloads`
   * - ``channels``
     - Each batch of live values the channel finder's value reader fetched,
       one allowed entry per batch: ``subject`` ``channel_values_read``,
       ``reason`` ``batch_read``, ``detail`` ``target=<target> channel_count=<n>``,
       ``session`` ``channels:<pid>``
   * - ``server_fleet``
     - Each refresh cycle of the server fleet service, one allowed entry per
       cycle under the service's identity ``server-fleet``: ``subject``
       ``fleet_cycle``, ``reason`` ``fleet_read``, ``detail``
       ``target=<target> channel_count=<n> cycle=<n>``, ``session``
       ``server_fleet:<target>:<pid>``
   * - ``preflight`` (written as ``queueserver`` and as each lane's
       ``<lane>-queueserver``)
     - Whether a queued plan's declared channels answered before it moved, per
       run: ``allowed`` (``all_responded`` or ``skipped``) or ``refused``
       (``unresponsive``), with the lane, the target and the counts in
       ``detail``
   * - ``auth_sidecar`` (written as ``sidecar``)
     - Logins and login refusals, where a deployment has a login wall
   * - ``safety_watchdog``
     - Each watchdog's verdict on a prompt, its failures, and the operator's
       answer to a flag --- see :ref:`reference-watchdog`

``decision`` reads ``allowed`` or ``refused`` on almost all of them.
``hook_approval`` has three words of its own, all on the same
``tool_use_id``. ``ask`` comes first, then either ``approved`` or ``denied``:

- ``ask``: the hook put the call in front of an approver.
- ``approved``: the harness reported that the call ran.
- ``denied``: the turn ended without it --- declined or interrupted.

A write the switch's *allowed* position let run has no ``ask``: its
``approved`` names ``approver=write_switch`` in ``detail``.
``safety_watchdog`` has its own too: ``flagged``, ``clear``, ``unavailable``,
``stop``, ``continue`` and ``stop_unconfirmed``.

Some of that is chatter rather than safety: every request that changes state is
recorded, so moving a panel around the terminal leaves ``http_mutation``
entries next to the config edits. One asymmetry is worth knowing
before you go looking. A *refused* WebSocket upgrade is recorded; an admitted
one is not. A live session's activity is its tool records, not its
connection.

.. _audit-trail-record:

The record
==========

One shape covers every surface, so one reader handles a refused config key
and a refused control-system write alike. It is the ``audit`` entry's body, one
JSON object:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - What it holds
   * - ``ts``
     - UTC timestamp to the millisecond, ``YYYY-MM-DDTHH:MM:SS.mmmZ``
   * - ``surface``
     - Which layer decided
   * - ``actor``
     - Who was acting, from the terminal login where there is one
   * - ``posture``
     - The write posture in force at the time, ``sandbox`` or ``writes``. The
       protected set is closed in both; this says what else was in force
   * - ``posture_source``
     - Which surface stamped the record --- ``spawn`` (the operator websocket,
       whose id is minted per connection), ``live`` (a session the posture
       surface can address: a terminal's PTY pool key, or a chat id in the
       bare-UUID grammar), ``app`` (a web request, which belongs to no
       session), ``process`` (no marker at all, as in a CLI run). Never guessed
       from the posture value
   * - ``session``
     - The session the record is filed under --- a terminal or chat session,
       ``kernel:<id>`` for a notebook kernel, or ``null`` where the emitter
       names none. An identifier the trail joins on, and nothing more: the
       write posture it describes belongs to the deployment
   * - ``on_behalf_of``
     - The person a service decided for, where the identity the record is
       filed under is not that person: the user a login was for, the owner of
       a queued plan. Absent when there is no such person
   * - ``tool_use_id``
     - The agent harness's id for the tool call the record is about. Present
       on records a tool call produced --- the hooks, the MCP servers, the
       Python executor --- and absent elsewhere. It is the key that joins a
       record to its ``tool_call`` record and to the tool call in the agent's
       own transcript
   * - ``subject``
     - What the decision was about: a dotted config key, a tool name, or the
       project-relative path when a whole file is the target
   * - ``decision``
     - ``allowed``, ``refused``, ``ask``, ``approved`` or ``denied``
   * - ``reason``
     - Short machine-readable reason --- ``protected_key``, ``reserved path``,
       ``reserved path in ownership store``; a control-system write the
       write posture refused reads ``posture`` on every surface (the hook,
       the MCP server and the Python executor all spell it the same way);
       ``code_review`` is a code review's own record, on ``hook_approval`` (a
       Python run, ahead of its prompt), ``executor`` (a run no prompt reviewed)
       or ``hook_code_review`` (a notebook edit)
       (:ref:`architecture-safety-chain-code-review`). The
       login service has a vocabulary of its own --- see
       :ref:`audit-trail-login-refusals`
   * - ``detail``
     - Surface-specific context: for a protected-set refusal, the file the
       write was aimed at (``target=``) and the channel that owns it, named
       the same way the refusal message names it; on the web surfaces, the
       login the request came from --- see :ref:`audit-trail-identity-keys`.
       An MCP server's own record adds ``approval=approved approver=<who>``
       when an approval (a person's or the switch's) let the call through, and a control-target
       switch adds ``from_target=`` and ``to_target=``. A control-system write
       adds the account and host the control system sees it from, and the
       person behind a dispatched run or a queued plan; see
       :ref:`audit-trail-attribution`
   * - ``role``
     - The role the actor held, where the decision was bound to one: on
       ``auth_sidecar`` the role the session was minted with, or the role a
       refused login was for, where one is known; on the web
       surfaces the role the login service forwarded. Absent otherwise
   * - ``source``, ``source_truncated``
     - On ``executor`` only: the code a refused run tried to execute, and
       ``true`` where it was cut --- see :ref:`audit-trail-payloads`

A ``PUT`` that would have changed many protected keys at once names the first
ten and counts the rest in the message, but **every changed key gets its own
entry**. The cap trims the message, never the audit. A refused request leaves
exactly those entries and no others. The surface that decided files the record.
The layers around it stand aside rather than filing the same refusal
again.

.. note::

   **Recording is best-effort; refusing is not.** An unwritable spool or a
   record that is down degrades the trail. It never turns a refusal into
   a server error. An error that reads like the gate malfunctioned is the one
   shape an operator could mistake for a gate that failed open.

.. _audit-trail-identity-keys:

The login behind the record
---------------------------

Where a deployment has a login wall, the two web surfaces ---
``http_mutation`` and ``web_auth`` --- record who the request came
from in ``detail``, as up to three keys. Which of them are present is itself
part of the message:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - What it holds
   * - ``account=``
     - The roster account the request is on --- the card named in the URL, and
       the name the login service checked the session against. Present on
       every record where the request carried a login at all
   * - ``expected_account=``
     - The account this container serves, written **only when the forwarded
       account is not it**. Its presence is the whole signal: one person's
       authorization arrived at another person's container. A request on the
       right card never writes the key. The same case logs a warning, and it
       is recorded rather than refused
   * - ``oidc_subject=``
     - Who proved the login. Under ``oidc`` that is the identity the provider
       asserted --- an opaque id or an email; on a :ref:`shared card
       <multi-user-shared-card>` under ``password`` it is the opener's roster
       name. Written only where it differs from the account, so a password
       deployment sees the key on shared cards alone, recording the person
       beside the card they opened. Where the card's ``access:`` rule admitted
       the session --- somebody the roster does not name, covered by a
       ``user:`` or ``domain:`` principal --- the key holds the identity the
       provider asserted, which is the value that principal was matched
       against. Such a session has no opener, and none is recorded

Two forwarded headers carry that from the login service through nginx:
``X-Osprey-Auth-Account`` names the card, ``X-Osprey-Auth-Subject`` names the
login that proved it. Under ``auth.method: password`` they hold the same value
on a person's own card, because the roster username *is* the proof. On a shared
card, the subject header names the opener instead. Under ``oidc``, the two
part on every card. Where a card's ``access:`` rule admitted the session, that
header carries the asserted identity rather than a roster name. Either way only
the account is a name a container can compare itself against.

A deployment that pins an older login-service image with ``auth.image`` gets no
account header. The container then falls back to comparing the subject, as it
did before this release. Usually the mapped subject is not the roster name
but an opaque ``sub`` or an email. Wherever it is not the roster name, it never
matches, so ``expected_account=`` and a warning ride every audited request.
Building against this release's image is what clears it.

.. _audit-trail-attribution:

Who the control system saw
--------------------------

A Channel Access or PV Access server, and a gateway's put-log, record the
account name of the process that made each write. That name is the card's
``control_identity`` on a personal card behind a login wall
(:ref:`multi-user-control-identity`), a fixed ``osprey-*`` service name on a
shared writer, and ``osprey`` everywhere else. The audit trail records the
same name beside the person, so a put-log line can be joined back to who asked
for the write.

The names are read in the process that writes, never from an environment
variable. They travel as keys in ``detail`` on a plain record, and as noted
``facts`` on a :ref:`tool-call record <audit-trail-tool-call>`.
``ca_user``, ``ca_host`` and ``owner`` are in both:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - What it holds
   * - ``ca_user=``
     - The account name the control system sees the write arrive under
   * - ``ca_host=``
     - The host name of the writing container
   * - ``owner=``
     - The person a shared writer acted for: the owner of a dispatched run,
       or of a queued Bluesky plan. Written only when there is a person to
       name
   * - ``channel=``
     - The channel a notebook kernel wrote or was refused
   * - ``channels``
     - The channels a Python executor run attempted to write, in the order
       first attempted. A fact on the tool-call record only, because it can be
       long

Each write route leaves a different record, and joins the put-log by a
different key:

.. list-table::
   :header-rows: 1
   :widths: 18 20 40 22

   * - Route
     - Name on the wire
     - Audit record naming the person
     - Join key to the put-log
   * - ``channel_write``
     - The card's identity
     - The call's own record, with ``ca_user`` and ``ca_host``
     - Account, channel, time
   * - Notebook kernel write
     - The card's identity
     - One ``allowed`` record per channel on ``notebook_kernel``,
       filed after the put: reason ``write_landed`` when the write was
       verified, ``write_unconfirmed`` when the value was sent but not
       verified. ``detail`` carries ``channel=``, ``ca_user=`` and
       ``ca_host=``
     - Account, channel, time
   * - Refused notebook kernel write
     - None; nothing reached the wire
     - The kernel's refusal record, with ``channel=`` and ``ca_user=``
     - None
   * - Refused client-library import
     - None; nothing reached the wire
     - The kernel's refusal record, reason ``raw_client_import``, with
       ``package=`` or ``library=`` and ``ca_user=``
     - None
   * - Python executor write
     - The card's identity
     - The ``python_execute`` record, with ``ca_user`` and ``ca_host``, and
       ``channels`` on the tool-call record. A run killed mid-way lists what it
       attempted before it stopped
     - Account, time window, channel when listed
   * - Dispatched run
     - ``osprey-dispatch-<i>``
     - The worker's tool-call records, with ``owner`` naming the person the
       run belongs to
     - Worker name, channel, time
   * - Bluesky plan on a lane OSPREY renders
     - ``osprey-bluesky`` or ``osprey-bluesky-<lane>``
     - The lane's ``preflight`` record. ``detail``
       carries ``lane=``, ``target=``, ``owner=`` when the plan was queued for
       a person, and the planned channels: their count (``addresses=``), a
       digest of the full sorted set (``digest=``), as many names as fit
       (``channels=``), and ``truncated=`` saying whether any were left out
     - Lane name, time window, channel in the plan
   * - Bluesky plan on an external-worker lane
     - The facility worker's account
     - None in OSPREY; the facility's RE Manager writes under its own account
     - None

The name is attribution, not authentication: see
:ref:`architecture-safety-chain-owner`.

.. _audit-trail-login-refusals:

Why a login was refused
-----------------------

The ``auth_sidecar`` surface records every login and every login refusal, and
``reason`` is the category it was refused under. Four of those categories
belong to a card whose ``access:`` key names a
:ref:`principal set <multi-user-shared-card>`:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - ``reason``
     - What was refused
   * - ``hosted_domain_mismatch``
     - The token's ``hd`` claim disagrees with the domain of the email address
       the same token asserts --- one token saying two different things about
       where its subject belongs
   * - ``unverified_email``
     - The token carries ``email_verified: false``. Only that explicit denial
       counts: a provider that leaves the claim out has said nothing, and
       silence is not read as a refusal
   * - ``no_covering_principal``
     - Every principal on the card was consulted and none of them admits the
       asserted identity. The set only ever grants, so an identity nothing on
       the card covers is refused
   * - ``unsafe_asserted_identity``
     - The identity the provider asserted cannot be carried in an identity
       header, so no session naming it could be minted

**The first two are login-time gates, and they do not re-evaluate.** Neither
claim is written into the session, so no later request can be measured against
it. A token is refused for either reason at the moment it arrives. A
session already open is untouched by what those claims would say now. Principal
coverage is the opposite. The card's principal set is matched against the
session's identity on *every* request, so withdrawing a principal closes the
card on the next one.

``detail`` on these records names a claim at most. The asserted address, its
domain, and the value of the hosted-domain claim are never written to the
trail.

A password login refused because a guess missed files ``bad_credential``, the
same for a wrong password, an unprovisioned user and an unknown name. A login
whose user's stored hash cannot be evaluated files ``credential_unevaluable``
instead: the browser sees the ordinary refusal, and the fix is
``osprey users passwd <user>``.

A login at ``/auth/enter``, which names no card
(:ref:`multi-user-own-terminal-entry`), files ``no_card`` when it proved who
arrived but no card admits them. The fix is the roster or a card's
``access:``, never the password or the provider. A card-less single sign-on
refused before any card is known files under the subject ``(sign-in)``, never
under the asserted identity.

.. _audit-trail-tool-call:

The tool-call record
====================

The default records hold identifiers and, except on the two surfaces in
:ref:`audit-trail-payloads`, never values. Beside them, every
osprey MCP server files one ``audit`` entry on the ``tool_call`` surface for
each call that ran against something worth naming. Something worth naming is
a control target, an approval, or facts the tool noted while it ran. There is
no switch; it is always written.

It carries no arguments and no result: the agent's transcript, which the record
holds too, has both once, joined by ``tool_use_id``. Nor does it repeat the
decision and reason the default record for the same call holds. It does not use
the default record shape:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Field
     - What it holds
   * - ``ts``, ``surface``, ``actor``, ``posture``, ``posture_source``, ``session``
     - As in :ref:`the record <audit-trail-record>`; ``surface`` is always
       ``tool_call``
   * - ``session_id``
     - The agent harness's conversation id
   * - ``tool_use_id``
     - The harness's id for this call --- the key the default records carry too
   * - ``duration_ms``
     - How long the call took, in milliseconds
   * - ``server``, ``subject``
     - The MCP server's tool prefix, and the ``mcp__<prefix>__<tool>`` name
   * - ``approval``
     - ``{"outcome": "approved", "approver", "permission_mode", "position"}``
       when an approval let the call through, else ``null``; ``position`` is
       the switch position a governed call ran under, else ``null``
   * - ``target``, ``generation``
     - The control target and its generation when the call started
   * - ``facts``
     - What the tool noted while it ran --- for a control-system write, the
       limits verdict, each channel's value before the write, and the
       attribution facts in :ref:`audit-trail-attribution`

The Tiled catalog a plan lane writes is not part of the audit trail. It stays
out of the agent record and the archive. It is beamline data, with its own
retention and backup, not a record of what the agent was asked and did.

.. _audit-trail-identity-ladder:

Which directory a record lands in
=================================

The acting identity is resolved once, by one ladder. The same answer is
used twice: as the record's ``actor`` field and as the spool directory the
entry is written to, ``var/spool/<identity>/``. The record takes the identity
from that directory, never from the entry, so an entry cannot claim to be
someone else's. Resolving those separately is how a trail starts naming one
actor while filing under another, so there is only ever one resolution. Most
specific first:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Rung
     - When it answers
   * - ``OSPREY_TERMINAL_USER``
     - A multi-user terminal container. The name is the roster entry's, so a
       real person is behind the record.
   * - ``OSPREY_AUDIT_IDENTITY``
     - A container that hosts no single person: a framework service's key, or
       ``sidecar`` for the login service. Rendered by the same derivation that
       names the container's spool mount, so the writer's path and the mounted
       path cannot diverge.
   * - The local account
     - The single-user laptop case, where the process account *is* the person.
       ``osprey web``, ``chat`` and ``query`` file under the name the build
       recorded for it, ``deployment.host_identity``: the login in lowercase,
       so ``GMartino`` files as ``gmartino``. State a name in ``profile.yml``
       to choose another.
   * - ``unknown``
     - An honest floor. A slim image often has no account entry for its uid;
       that is routine, and an unresolvable identity must never cost the
       record.

**The hostname is never a rung.** It looks like an identity and is not one. A
host-network container reports the shared host's name, so every service on the
box would collide into one identity. A bridge-network container reports a
fresh container id on every restart.

A value carrying a path separator, or naming ``.`` or ``..``, is not a usable
identity and falls to the next rung. The same string becomes a directory name,
and ``../elsewhere`` would file one service's records under another's spool.

**These variables are the framework's, not yours to set.** The build renders
them into each container from the roster and the service derivation. Setting
one by hand in a shell, a compose override or an MCP server's ``env:`` block
does not relabel a record; it aims one process's records at another's spool.
That is why they are *stripped* from every MCP server spec the build renders,
together with the session's control-target and write-posture markers. A server
spec that could set any of them could quietly repoint or shed the
evidence of what it did.

Who can read it
===============

**The record decides.** Every process reads the record under a login of its
own, and the record answers each login only what that login may see. A
terminal's login reads what its own identity wrote, so alice's terminal cannot
read bob's entries, though both are in one record. Requests are the one
exception: a receiver's terminal reads every request
(:ref:`audit-trail-requests`). Inside a container the admin
tier reads its own entries without a shell. ``GET /api/audit/recent`` returns
the newest ``audit`` entries this identity wrote, newest first, behind the same
switch as the Config panel (``web.config_panel.enabled``). It never reaches
another identity's.

**The deployment-wide view is a reader's.** A reader is a person the profile
names under ``agent_record.readers``. A question spanning several people
is answered by a reader, on the history page or with a reader key
(:ref:`agent-record-readers`). Past the retention
window, it is answered from the archive on the deploy host, where whoever owns
``var/archive/`` reads every day's export.

.. _audit-trail-requests:

Requests
========

A request a person files from a web terminal, and every answer to it, lives in
the same record as ``request`` entries
(:doc:`/how-to/web-terminal/multi-user/requests`). The record never changes a
request: each event appends one entry, and the request is what those entries
add up to.

- **Who writes them.** Only terminal logins and the host identity; the
  record refuses a ``request`` entry from any other source. The entry's
  ``event`` field is one of ``filed``, ``reply``, ``closed``, ``seen``,
  ``stale``, ``issue``, ``posted`` and ``change``. A request is open until its
  first valid ``closed`` entry, which carries the ``cause`` (``declined``,
  ``closed``, ``withdrawn``, ``lifted``, ``library_added`` or
  ``library_rejected``) and the reason or note; nothing reopens it. A
  ``filed`` entry may name the session its sender attached. ``stale`` is
  written by the host when a start can no longer check the request, with the
  reason. ``issue`` is a receiver's confirmed tracker draft: its title, body
  and labels. An entry the host command wrote carries ``via: "host"``. A
  ``posted`` entry, saying what posting an ``issue`` to the tracker gave (the
  issue's URL, or the error and whether it is retried), is written by the
  record service itself and by nothing else. So is a ``change`` entry, saying
  what the record service did with a Machine data request's limit change
  (:ref:`multi-user-requests-changes`): ``prepared`` (the pull or merge
  request's URL, with ``field``, ``old`` and ``new``), ``skipped`` (why it is
  not preparable, with ``held_by`` naming the request that holds the
  channel's change when that is the reason; such a request is tried again and
  the latest skip is the one shown), ``closed`` (``closed``, ``was_closed`` or
  ``was_merged``, after the request closed) or ``error`` (why an attempt
  failed; it is retried). A ``posted`` or ``change`` entry from any other
  author is never shown, and neither changes a request's state.
- **Who may answer.** When an entry arrives the record stamps it with its
  author's standing (person, receiver, host or none) from the deployment's
  config; a standing the entry itself claims is discarded. An answer whose
  author had no right to give it stays in the record and is never shown.
- **Who reads them.** A terminal login reads the requests it sent and the
  Notices; a receiver and the host read every request. A named reader whose
  ``kinds`` include ``request`` reads the entries as it reads any kind. The
  session a sender attached is returned, up to the moment of filing and only
  the sender's own entries, only to a login that may read that request.
- **How long they stay.** A request's entries are kept while it is open,
  however old, and leave together once it closed more than
  ``agent_record.retention_days`` ago. The attached session's entries up to
  the moment of filing stay as long. The archive copies them by arrival day
  like any entry.

.. _audit-trail-payloads:

What the trail is not
=====================

**It is append-only, not tamper-evident.** Entries are only ever added, and
OSPREY never rewrites one; it removes them only by whole day, under the
retention rule below, sparing the entries of requests it still keeps. But there is no hash chain and no signature. Anyone who
can write the record's files or the archive can edit or delete entries ---
the host's administrator included. Nothing in a later read would show
that they had. It is an operational record of what the deployment
decided, which is what answers "what happened here". If you need something that
holds against someone with write access, ship the archive's day files off the
host as they are written. Send them to a collector the deployment cannot reach
back into.

**The record keeps it for a window; the archive keeps it for good.** The
record removes whole arrival days past ``agent_record.retention_days``, except
the entries of a request that is open or closed within the window
(:ref:`audit-trail-requests`). It removes only the days the archive already
holds, so no entry leaves the record before it has a lasting copy. Nothing in OSPREY deletes the archive's exports
except ``osprey reset --purge-audit``, which marks each day it purged in that day's
manifest.

**Two surfaces carry a payload:** ``executor`` and ``canopy``. Every other
default record holds identifiers and config keys only: a surface name, a
username, a tool name, a dotted key, a short reason. It never holds a config
value, a prompt, or an agent message. A record of a write that does not say
what the write *was* is an alert, not an audit trail, so there are two
exceptions:

- **The Python executor.** A refused run records the code it refused, whole, in
  a ``source`` field (8000 characters, with ``source_truncated: true`` where a
  longer script was cut).
- **A CANOPY panel write.** Every record of a panel write --- the attempt,
  its outcome, a refusal --- carries the value, as the last two ``detail``
  tokens, ``value_len=<n> value=<text>``. ``value_len`` is the length of the
  whole value. The text keeps at most 256 characters, fewer where the rest of
  ``detail`` leaves less room. It is written as a JSON string with no
  whitespace, so a value cannot forge a token. A panel write is one click with
  no tool call behind it, so no tool-call record holds the value.

This matters for anyone reading or forwarding the trail. ``executor``
contains whatever the agent tried to run, including anything the conversation
put into the script. ``canopy`` contains every value a person sent to the
machine from a panel. Give both the same care as the code and the setpoints
themselves, and expect ``executor`` to be the surface that grows.
