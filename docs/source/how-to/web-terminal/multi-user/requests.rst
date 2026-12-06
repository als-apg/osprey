.. _multi-user-requests:

===========================
Receive and Answer Requests
===========================

A person in a signed-in web terminal files a **request** when they need
something only the people who run the deployment can change: a channel's
limits, write access, a published panel, a Python package, a fix for
something broken. The logins that may edit the deployment, the
**receivers**, see it in their terminal and answer it. This page is for the
people who run the deployment: who receives, what closes a request, the
attached session, the host command, the config keys, tracker drafts,
prepared limit changes and how long the record keeps a request.

A request is a thread with two states, ``open`` and ``closed``. A closed
thread says in one line how it closed and who or what closed it. Where the
deployment can see the change it asked for, a start or the CANOPY host review
closes it. Where it cannot, a receiver closes it with a note.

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
- **No receiver signed in.** The request stays open.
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
entries as it reads any kind. The session a sender attached is read only
through its request, by the sender and the receivers
(:ref:`multi-user-requests-session`).

.. _multi-user-requests-answers:

What each answer does
=====================

An answer, in a terminal or from ``osprey requests``, writes one entry to the
agent record. Nothing else in the deployment changes. Two things reach outside
OSPREY, both posted by the record service within a minute: a tracker issue a
receiver drafted and confirmed, when ``requests.tracker.*`` is set
(:ref:`multi-user-requests-draft`), and a prepared limit change, when
``requests.changes.*`` is set (:ref:`multi-user-requests-changes`). Filing a
request posts nothing to the tracker.

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 560" role="img" aria-labelledby="rq-answers-title rq-answers-desc">
     <title id="rq-answers-title">What each answer to a request does</title>
     <desc id="rq-answers-desc">Six lanes: the sender's terminal, the agent record, the receiver's terminal or the host command, the deployment's start and CANOPY host review, and, only when configured, a tracker and a limits repository. Filing opens the thread; for a Machine data request from a refused limit, with a limits repository, the record service opens a pull or merge request. A reply joins the thread and reaches nothing outside OSPREY. A receiver's confirmed draft is posted as a tracker issue by the record service. The first close stands: a start that lifts the refusal closes the thread lifted and notes an open pull or merge request; the CANOPY host review closes a Publish request added to the library or rejected; a receiver declines a checked thread with a reason, or closes any other thread with a note; the sender withdraws it. A decline or withdrawal closes an open pull or merge request with a note.</desc>
     <defs>
       <marker id="rq-answers-arr" viewBox="0 0 8 6" refX="7" refY="3" markerWidth="8" markerHeight="6" orient="auto-start-reverse">
         <polygon points="0,0 8,3 0,6" fill="context-stroke"/>
       </marker>
     </defs>

     <line class="ll" x1="195" y1="56" x2="195" y2="502"/>
     <line class="ll" x1="335" y1="56" x2="335" y2="502"/>
     <line class="ll" x1="475" y1="56" x2="475" y2="502"/>
     <line class="ll" x1="615" y1="56" x2="615" y2="502"/>
     <line class="ll" x1="760" y1="56" x2="760" y2="502"/>
     <line class="ll" x1="890" y1="56" x2="890" y2="502"/>

     <rect class="nb" x="132" y="16" width="126" height="40" rx="6"/>
     <text class="tn" x="195" y="34" text-anchor="middle">sender's terminal</text>
     <text class="ts" x="195" y="48" text-anchor="middle">files, withdraws</text>
     <rect class="nb-foc" x="272" y="16" width="126" height="40" rx="6"/>
     <text class="tn" x="335" y="34" text-anchor="middle">agent record</text>
     <text class="ts" x="335" y="48" text-anchor="middle">the thread</text>
     <rect class="nb" x="412" y="16" width="126" height="40" rx="6"/>
     <text class="tn" x="475" y="34" text-anchor="middle">receiver</text>
     <text class="ts" x="475" y="48" text-anchor="middle">or osprey requests</text>
     <rect class="nb" x="552" y="16" width="126" height="40" rx="6"/>
     <text class="tn" x="615" y="34" text-anchor="middle">deployment</text>
     <text class="ts" x="615" y="48" text-anchor="middle">start, host review</text>
     <rect class="nb-ext" x="700" y="16" width="120" height="40" rx="6" style="stroke-dasharray: 4 3"/>
     <text class="tn" x="760" y="34" text-anchor="middle">tracker</text>
     <text class="ts" x="760" y="48" text-anchor="middle">requests.tracker.*</text>
     <rect class="nb-ext" x="830" y="16" width="120" height="40" rx="6" style="stroke-dasharray: 4 3"/>
     <text class="tn" x="890" y="34" text-anchor="middle">limits repository</text>
     <text class="ts" x="890" y="48" text-anchor="middle">requests.changes.*</text>

     <!-- file -->
     <text class="tn" x="20" y="101">File</text>
     <line class="e" x1="195" y1="97" x2="291" y2="97" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="243" y="91" text-anchor="middle">files it</text>
     <rect class="nb-foc" x="293" y="82" width="84" height="30" rx="5"/>
     <text class="tn" x="335" y="101" text-anchor="middle">open</text>
     <line class="e e-dash" x1="377" y1="97" x2="888" y2="97" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="825" y="91" text-anchor="middle">limit refusal: PR/MR</text>

     <!-- reply -->
     <text class="tn" x="20" y="151">Reply</text>
     <line class="e" x1="195" y1="147" x2="291" y2="147" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="243" y="141" text-anchor="middle">reply</text>
     <line class="e" x1="475" y1="147" x2="379" y2="147" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="427" y="141" text-anchor="middle">reply</text>
     <rect class="nb-in" x="293" y="133" width="84" height="28" rx="5"/>
     <text class="tn" x="335" y="151" text-anchor="middle">thread</text>
     <text class="ta" x="760" y="151" text-anchor="middle">nothing outside OSPREY</text>

     <!-- draft -->
     <text class="tn" x="20" y="201">Draft, Confirm</text>
     <line class="e" x1="475" y1="197" x2="379" y2="197" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="427" y="191" text-anchor="middle">confirm</text>
     <rect class="nb-in" x="293" y="183" width="84" height="28" rx="5"/>
     <text class="tn" x="335" y="201" text-anchor="middle">issue</text>
     <line class="e e-dash" x1="377" y1="197" x2="758" y2="197" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="690" y="191" text-anchor="middle">issue posted</text>

     <line class="divider" x1="20" y1="232" x2="940" y2="232"/>
     <rect class="mask" x="16" y="219" width="196" height="11"/>
     <text class="te" x="20" y="227">CLOSING: THE FIRST CLOSE STANDS</text>

     <!-- lifted by a start -->
     <text class="tn" x="20" y="276">Start</text>
     <line class="e" x1="615" y1="272" x2="379" y2="272" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="545" y="266" text-anchor="middle">refusal lifted</text>
     <rect class="nb-st" x="293" y="257" width="84" height="30" rx="5"/>
     <text class="tn" x="335" y="276" text-anchor="middle">lifted</text>
     <line class="e e-dash" x1="377" y1="281" x2="888" y2="281" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="825" y="276" text-anchor="middle">note, if still open</text>

     <!-- canopy host review -->
     <text class="tn" x="20" y="326">Host review</text>
     <line class="e" x1="615" y1="322" x2="379" y2="322" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="545" y="316" text-anchor="middle">accept, reject</text>
     <rect class="nb-st" x="293" y="305" width="84" height="36" rx="5"/>
     <text class="tn" x="335" y="320" text-anchor="middle">library</text>
     <text class="ts" x="335" y="334" text-anchor="middle">added, rejected</text>

     <!-- decline -->
     <text class="tn" x="20" y="376">Decline</text>
     <line class="e" x1="475" y1="372" x2="379" y2="372" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="427" y="366" text-anchor="middle">reason</text>
     <rect class="nb-st" x="293" y="357" width="84" height="30" rx="5"/>
     <text class="tn" x="335" y="376" text-anchor="middle">declined</text>
     <line class="e e-dash" x1="377" y1="381" x2="888" y2="381" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="825" y="376" text-anchor="middle">closed, note</text>

     <!-- close -->
     <text class="tn" x="20" y="426">Close request</text>
     <line class="e" x1="475" y1="422" x2="379" y2="422" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="427" y="416" text-anchor="middle">note</text>
     <rect class="nb-st" x="293" y="407" width="84" height="30" rx="5"/>
     <text class="tn" x="335" y="426" text-anchor="middle">closed</text>
     <text class="ta" x="545" y="426" text-anchor="middle">nothing checks it</text>

     <!-- withdraw -->
     <text class="tn" x="20" y="476">Withdraw</text>
     <line class="e" x1="195" y1="472" x2="291" y2="472" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="243" y="466" text-anchor="middle">withdraw</text>
     <rect class="nb-st" x="293" y="457" width="84" height="30" rx="5"/>
     <text class="tn" x="335" y="476" text-anchor="middle">withdrawn</text>
     <line class="e e-dash" x1="377" y1="481" x2="888" y2="481" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="825" y="476" text-anchor="middle">closed, note</text>

     <line class="e e-dash" x1="20" y1="522" x2="52" y2="522"/>
     <text class="ts" x="60" y="525">only with that lane configured; the record service posts within a minute</text>
     <text class="ts" x="60" y="539">PR/MR: a pull or merge request on the limits file, for a Machine data request the limits refused</text>
     <text class="ts" x="60" y="553">a closed thread takes no reply and no other close</text>
   </svg>
   </div>

A reply joins the thread and goes nowhere else. Replies are taken while the
thread is open; a closed thread is read-only, and its sender files a new
request instead. Among closes the first to arrive stands, and a later one
answers ``closed``.

In a receiver's terminal, an open request offers **Reply** and one closing
answer, with a line that says what closes it:

- **Decline**, with a reason, on a thread a start or the CANOPY host review
  checks. It says the deployment will not make the change.
- **Close request**, with a note, on a thread nothing checks. The note says what was
  done, or why nothing will be.
- **Draft with agent**, when a tracker is configured and the thread has no
  issue yet (:ref:`multi-user-requests-draft`).

The sender may **Reply** and **Withdraw** while the thread is open.

.. figure:: /_static/screenshots/requests_answer_light.png
   :class: only-light
   :figclass: only-light
   :alt: alice's open Machine data request for HCM01 as she sees it: its
         facts, carol's question and alice's reply in the thread, the
         lines saying a start closes it when the limits admit the asked
         value and Withdraw takes it back, a reply field, and Reply and
         Withdraw
   :width: 100%

   alice's view of her open Machine data request.
   Captured with OSPREY |captured_requests_answer|.

.. figure:: /_static/screenshots/requests_answer_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: alice's open Machine data request for HCM01 as she sees it: its
         facts, carol's question and alice's reply in the thread, the
         lines saying a start closes it when the limits admit the asked
         value and Withdraw takes it back, a reply field, and Reply and
         Withdraw
   :width: 100%

   alice's view of her open Machine data request.
   Captured with OSPREY |captured_requests_answer|.

A closed thread ends with one entry saying how it closed, and offers no
answer: ``Closed threads take no reply. File a new request instead.`` A close
nobody wrote, a start's or a withdrawal, is one line, for example ``Lifted by
a start · login bob may now write``. A decline or close is the closer's
message, headed ``Declined by carol`` or ``Closed by carol`` over the reason
or note. A close written on the host, from ``osprey requests`` or a
scenario's seed, reads ``the host``: for example ``Closed by the host`` over
the note ``lmfit is in the python executor from the next terminal
rebuild``.

.. figure:: /_static/screenshots/requests_closed_light.png
   :class: only-light
   :figclass: only-light
   :alt: alice's closed Access request for the write tier allowed on the
         storage ring: the thread ending in the host's message headed
         Closed by the host with its reason, the line saying closed threads
         take no reply, and no reply field
   :width: 100%

   A closed thread. Captured with OSPREY |captured_requests_closed|.

.. figure:: /_static/screenshots/requests_closed_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: alice's closed Access request for the write tier allowed on the
         storage ring: the thread ending in the host's message headed
         Closed by the host with its reason, the line saying closed threads
         take no reply, and no reply field
   :width: 100%

   A closed thread. Captured with OSPREY |captured_requests_closed|.

.. _multi-user-requests-closing:

What closes each kind
---------------------

What can close a thread on its own is decided by what it asks for, not by
where it was filed or who filed it:

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Kind, filed from
     - What closes it
     - A receiver's answer
   * - Machine data: a write the limits refused for a bound, an unlisted
       channel or a read-only one, naming the channel and the asked value
     - A start whose built limits admit the value on the channel: closed
       ``lifted`` (:ref:`multi-user-requests-start`). With a limits
       repository the record service also opens a pull or merge request at
       filing (:ref:`multi-user-requests-changes`).
     - **Decline**, with a reason.
   * - Machine data: anything else, for example a refused step size, a value
       the limits admitted, or no asked value
     - Nothing. A receiver closes it with a note.
     - **Close request**, with a note.
   * - Access: write access on the sender's login. The form offers it as
       **Write access for this login** to a login that writes nothing; a
       write refused for that reason offers it on **Request access**; the
       agent files it when asked, titled ``Write access for login
       <sender>`` whatever title is sent. Filed from two places, it is one
       thread. A login whose tier in the deployment already writes cannot
       file it: the host reads it from the roster tiers it holds, a web
       terminal from its own write tier, and a login whose tier is decided at
       sign-in files it.
     - A start whose built roster gives the sender a tier that writes: closed
       ``lifted``. When the sender leaves the roster or their tier is decided
       at sign-in, the start marks it ``stale`` with the reason; from then
       on nothing checks it.
     - **Decline**, with a reason; **Close request**, with a note, once it is stale.
   * - Access: anything else, for example a call refused in a read-only run
       or for an unknown owner
     - Nothing. A receiver closes it with a note.
     - **Close request**, with a note.
   * - Publish: a CANOPY share
     - The CANOPY host review: ``canopy.push accept`` closes it
       ``library_added``, ``canopy.push reject`` closes it
       ``library_rejected`` with the reason.
     - **Decline**, with a reason.
   * - Publish: the form or the agent, with no push behind it
     - Nothing. A receiver closes it with a note.
     - **Close request**, with a note.
   * - Environment, Problem, Agent
     - Nothing. A receiver closes it with a note.
     - **Close request**, with a note.
   * - Notice
     - A receiver or ``osprey requests withdraw ID`` withdraws it. It
       closes ``expired`` 30 days after it was posted.
     - **Withdraw**. A Notice takes no reply, decline or close.

Every kind except a Notice may get one tracker issue
(:ref:`multi-user-requests-draft`). A request a scenario seeded is checked as
a filed one with the same facts and subject; the scenario's outcome, when it
states one, is written by the host whatever its cause.

A Machine data request for a value outside the limits, with a limits
repository and without one:

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 285" role="img" aria-labelledby="rq-limits-title rq-limits-desc">
     <title id="rq-limits-title">A Machine data request for a value outside the limits</title>
     <desc id="rq-limits-desc">With a limits repository: the request is filed from a refused write and is open; within a minute the record service opens a pull or merge request; the receiver opens it, reviews and merges it on the forge; the host pulls and runs osprey up -d --build; the start finds the built limits admit the value and closes the request lifted. A decline or a withdrawal instead closes the request and the pull or merge request, with a note. Without a repository: osprey requests prepare edits the limits file, the admin commits it, runs osprey up -d --build, and the start closes the request lifted.</desc>
     <defs>
       <marker id="rq-limits-arr" viewBox="0 0 8 6" refX="7" refY="3" markerWidth="8" markerHeight="6" orient="auto-start-reverse">
         <polygon points="0,0 8,3 0,6" fill="context-stroke"/>
       </marker>
     </defs>

     <text class="te" x="20" y="24">WITH A LIMITS REPOSITORY</text>
     <line class="e" x1="184" y1="64" x2="207" y2="64" marker-end="url(#rq-limits-arr)"/>
     <line class="e" x1="373" y1="64" x2="396" y2="64" marker-end="url(#rq-limits-arr)"/>
     <line class="e" x1="562" y1="64" x2="585" y2="64" marker-end="url(#rq-limits-arr)"/>
     <line class="e" x1="751" y1="64" x2="774" y2="64" marker-end="url(#rq-limits-arr)"/>
     <line class="e" x1="291" y1="92" x2="291" y2="126" marker-end="url(#rq-limits-arr)"/>
     <text class="ta" x="299" y="113">instead of a merge</text>

     <rect class="nb-foc" x="20" y="36" width="164" height="56" rx="6"/>
     <text class="tn" x="102" y="58" text-anchor="middle">request filed</text>
     <text class="ts" x="102" y="74" text-anchor="middle">from a refused write,</text>
     <text class="ts" x="102" y="85" text-anchor="middle">open</text>
     <rect class="nb" x="209" y="36" width="164" height="56" rx="6"/>
     <text class="tn" x="291" y="58" text-anchor="middle">PR/MR opened</text>
     <text class="ts" x="291" y="74" text-anchor="middle">by the record service,</text>
     <text class="ts" x="291" y="85" text-anchor="middle">within a minute</text>
     <rect class="nb" x="398" y="36" width="164" height="56" rx="6"/>
     <text class="tn" x="480" y="58" text-anchor="middle">review and merge</text>
     <text class="ts" x="480" y="74" text-anchor="middle">Open in the terminal,</text>
     <text class="ts" x="480" y="85" text-anchor="middle">merge on the forge</text>
     <rect class="nb" x="587" y="36" width="164" height="56" rx="6"/>
     <text class="tn" x="669" y="58" text-anchor="middle">build and start</text>
     <text class="ts" x="669" y="74" text-anchor="middle">pull, then</text>
     <text class="ts" x="669" y="85" text-anchor="middle">osprey up -d --build</text>
     <rect class="nb-st" x="776" y="36" width="164" height="56" rx="6"/>
     <text class="tn" x="858" y="58" text-anchor="middle">closed: lifted</text>
     <text class="ts" x="858" y="74" text-anchor="middle">by the start: the built</text>
     <text class="ts" x="858" y="85" text-anchor="middle">limits admit the value</text>
     <rect class="nb-st" x="209" y="128" width="164" height="44" rx="6"/>
     <text class="tn" x="291" y="147" text-anchor="middle">decline or withdraw</text>
     <text class="ts" x="291" y="162" text-anchor="middle">PR/MR closed, with a note</text>

     <line class="divider" x1="20" y1="192" x2="940" y2="192"/>
     <text class="te" x="20" y="208">WITHOUT A REPOSITORY</text>
     <line class="e" x1="184" y1="244" x2="207" y2="244" marker-end="url(#rq-limits-arr)"/>
     <line class="e" x1="373" y1="244" x2="396" y2="244" marker-end="url(#rq-limits-arr)"/>
     <line class="e" x1="562" y1="244" x2="585" y2="244" marker-end="url(#rq-limits-arr)"/>
     <line class="e" x1="751" y1="244" x2="774" y2="244" marker-end="url(#rq-limits-arr)"/>

     <rect class="nb-foc" x="20" y="216" width="164" height="56" rx="6"/>
     <text class="tn" x="102" y="238" text-anchor="middle">request filed</text>
     <text class="ts" x="102" y="254" text-anchor="middle">open</text>
     <rect class="nb" x="209" y="216" width="164" height="56" rx="6"/>
     <text class="tn" x="291" y="238" text-anchor="middle">prepare</text>
     <text class="ts" x="291" y="254" text-anchor="middle">osprey requests prepare</text>
     <text class="ts" x="291" y="265" text-anchor="middle">edits the limits file</text>
     <rect class="nb" x="398" y="216" width="164" height="56" rx="6"/>
     <text class="tn" x="480" y="238" text-anchor="middle">commit</text>
     <text class="ts" x="480" y="254" text-anchor="middle">the git command</text>
     <text class="ts" x="480" y="265" text-anchor="middle">prepare prints</text>
     <rect class="nb" x="587" y="216" width="164" height="56" rx="6"/>
     <text class="tn" x="669" y="238" text-anchor="middle">build and start</text>
     <text class="ts" x="669" y="254" text-anchor="middle">osprey up -d --build</text>
     <rect class="nb-st" x="776" y="216" width="164" height="56" rx="6"/>
     <text class="tn" x="858" y="238" text-anchor="middle">closed: lifted</text>
     <text class="ts" x="858" y="254" text-anchor="middle">by the start</text>
   </svg>
   </div>

Either way the start that runs with limits admitting the value closes the
request; the forge itself answers nothing (:ref:`multi-user-requests-changes`).

A Publish request from a CANOPY share, answered on the host:

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 214" role="img" aria-labelledby="rq-publish-title rq-publish-desc">
     <title id="rq-publish-title">A Publish request from a CANOPY share</title>
     <desc id="rq-publish-desc">A user asks the agent to share a screen and confirms. That files two records: a CANOPY push request with the screens in the user's data, and an open Publish request in the Requests list. On the host the admin runs canopy.push show to review, then canopy.push accept, which writes the screens into the library and closes the Publish request as added to the library. The admin commits the library and runs osprey up -d --build. Instead of accepting, canopy.push reject closes the Publish request as rejected, with the reason. When the Publish request was already declined or withdrawn in a terminal, canopy.push accept is refused and adds nothing.</desc>
     <defs>
       <marker id="rq-publish-arr" viewBox="0 0 8 6" refX="7" refY="3" markerWidth="8" markerHeight="6" orient="auto-start-reverse">
         <polygon points="0,0 8,3 0,6" fill="context-stroke"/>
       </marker>
     </defs>

     <text class="te" x="20" y="24">FROM A CANOPY SHARE</text>
     <line class="e" x1="160" y1="70" x2="174" y2="70" marker-end="url(#rq-publish-arr)"/>
     <line class="e" x1="316" y1="70" x2="330" y2="70" marker-end="url(#rq-publish-arr)"/>
     <line class="e" x1="472" y1="70" x2="486" y2="70" marker-end="url(#rq-publish-arr)"/>
     <line class="e" x1="628" y1="70" x2="642" y2="70" marker-end="url(#rq-publish-arr)"/>
     <line class="e" x1="784" y1="70" x2="798" y2="70" marker-end="url(#rq-publish-arr)"/>
     <line class="e" x1="402" y1="100" x2="402" y2="136" marker-end="url(#rq-publish-arr)"/>
     <text class="ta" x="410" y="122">instead of accept</text>
     <line class="e" x1="558" y1="100" x2="558" y2="136" marker-end="url(#rq-publish-arr)"/>
     <text class="ta" x="566" y="122">request already closed</text>

     <rect class="nb" x="20" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="90" y="62" text-anchor="middle">share</text>
     <text class="ts" x="90" y="78" text-anchor="middle">user asks the agent,</text>
     <text class="ts" x="90" y="90" text-anchor="middle">confirms the push</text>
     <rect class="nb-foc" x="176" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="246" y="62" text-anchor="middle">two records</text>
     <text class="ts" x="246" y="78" text-anchor="middle">push request: screens</text>
     <text class="ts" x="246" y="90" text-anchor="middle">Publish request: open</text>
     <rect class="nb" x="332" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="402" y="62" text-anchor="middle">review</text>
     <text class="ts" x="402" y="78" text-anchor="middle">canopy.push show,</text>
     <text class="ts" x="402" y="90" text-anchor="middle">on the host</text>
     <rect class="nb" x="488" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="558" y="62" text-anchor="middle">accept</text>
     <text class="ts" x="558" y="78" text-anchor="middle">canopy.push accept</text>
     <text class="ts" x="558" y="90" text-anchor="middle">writes the library</text>
     <rect class="nb-st" x="644" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="714" y="62" text-anchor="middle">closed</text>
     <text class="ts" x="714" y="78" text-anchor="middle">library_added,</text>
     <text class="ts" x="714" y="90" text-anchor="middle">by the host review</text>
     <rect class="nb" x="800" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="870" y="62" text-anchor="middle">rebuild</text>
     <text class="ts" x="870" y="78" text-anchor="middle">commit the library,</text>
     <text class="ts" x="870" y="90" text-anchor="middle">osprey up -d --build</text>
     <rect class="nb-st" x="332" y="138" width="140" height="60" rx="6"/>
     <text class="tn" x="402" y="160" text-anchor="middle">reject</text>
     <text class="ts" x="402" y="176" text-anchor="middle">closed library_rejected,</text>
     <text class="ts" x="402" y="188" text-anchor="middle">with the reason</text>
     <rect class="nb-st" x="488" y="138" width="296" height="60" rx="6"/>
     <text class="tn" x="636" y="160" text-anchor="middle">accept refused</text>
     <text class="ts" x="636" y="176" text-anchor="middle">declined or withdrawn in a terminal:</text>
     <text class="ts" x="636" y="188" text-anchor="middle">nothing added; reject the push to close it</text>
   </svg>
   </div>

``canopy.push accept`` and ``canopy.push reject`` close the share's Publish
request. A **Decline** in the terminal does not touch the pending push, and
neither does the sender's **Withdraw**. ``canopy.push accept`` refuses a push
whose Publish request is already closed, names who closed it and adds nothing
to the library; reject the push on the host to close it
(:doc:`/how-to/web-terminal/canopy-library`).

.. _multi-user-requests-session:

The attached session
====================

The New request form carries a switch, **Attach this session
(recommended)**, for every kind except a Notice. It is on by default once the
session has a conversation, and off, with ``No session yet.``, before that.
Under it the form says ``Admins can read this session up to now.`` Every
filing from the form has it, including the ones a refusal, the safety switch,
a code review or **Report this answer** opens.

Attaching copies nothing. The request names the session it was filed from,
and the record answers it to the request's sender and receivers in the
request's dialog, under **Attached session**: the sender's prompts and the
agent's answers in that session, stamped at or before the filing, the newest
200 turns, with a count of the tool calls in the same window. The block is
collapsed, its summary counting the turns; opening it shows them. What the sender
typed after filing is not part of it. A login that is neither the sender nor
a receiver reads no session through the request, and a login that stops
being a receiver stops reading it.

.. figure:: /_static/screenshots/requests_session_light.png
   :class: only-light
   :figclass: only-light
   :alt: An open request as carol sees it, with its Attached session: the
         sender's prompts and the agent's answers up to the filing, and the
         line "Admins can read this session up to the filing."
   :width: 100%

   The attached session, as a receiver reads it.
   Captured with OSPREY |captured_requests_session|.

.. figure:: /_static/screenshots/requests_session_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: An open request as carol sees it, with its Attached session: the
         sender's prompts and the agent's answers up to the filing, and the
         line "Admins can read this session up to the filing."
   :width: 100%

   The attached session, as a receiver reads it.
   Captured with OSPREY |captured_requests_session|.

Only the form attaches, because only the form shows that line. A request the
agent filed with its ``request_file`` tool, and the Publish request a CANOPY
share files, carry no session. ``osprey requests list`` marks a request with
a session ``session``, and ``osprey requests show`` prints ``Session:
attached; receivers can read it up to the filing``.

.. _multi-user-requests-start:

Close at start
==============

A start closes the threads whose refusal the build has lifted. After a
detached ``osprey up`` or an ``osprey restart`` succeeds, the host reads what
``osprey build`` wrote, never the source files: the built limits,
``data/channel_limits.json`` in ``build/``, and the built roster tiers. Each
open thread a start checks (:ref:`multi-user-requests-closing`) is judged
against them:

- **Machine data** closes ``lifted`` once the built limits list the channel
  as writable and no bound excludes the asked value. A channel still missing
  from the built limits leaves the thread open: an unlisted channel is
  missing until its change is built.
- **Write access** closes ``lifted`` once the sender's built tier writes. It is
  marked ``stale`` when the sender is off the roster or their tier is decided
  at sign-in. A stale thread is not checked again, and a receiver closes it
  with a note.

Each thread closed or marked prints one line, for example
``request sp:alice:3f2a9c1e: the limits now admit 14.0 on
SR:MAG:HCM:02:CURRENT:SP; closed lifted``. The close is the host's.

An edit answers nothing until it is built, so make the change, then run:

.. code-block:: bash

   osprey up -d --build

or ``osprey build`` followed by ``osprey up -d``. How the limits file came to
admit the value does not matter: a merged prepared change
(:ref:`multi-user-requests-changes`), ``osprey requests prepare``, or a hand
edit. ``osprey build`` writes the built limits from ``facility/limits.yaml``,
or from the mounted machine repository's
(:doc:`/how-to/describe-your-facility`).

An attached ``osprey up`` hands the terminal to the containers and never
returns, so it closes nothing. ``osprey requests answered`` runs the same
step on demand against the current build, and prints ``No request is closed
by this build.`` when nothing changed. A failure after a start prints one
warning naming ``osprey requests answered`` and does not fail the start. A
request a scenario seeded is checked like any other.

Answer from the host
====================

``osprey requests`` reads and answers requests from the deploy host
(:ref:`cli-osprey-requests`):

.. code-block:: bash

   osprey requests list --state open
   osprey requests show sp:alice:3f2a9c1e
   osprey requests decline sp:alice:3f2a9c1e --reason "Use the test lane"
   osprey requests close sp:bob:91d0e2aa --note "Panel added to the shared set"
   osprey requests notice "Beam studies Tuesday" --text "No writes 08:00-16:00."

The host has a receiver's rights and follows a receiver's rules: ``decline``
needs a reason and a thread a start or the CANOPY host review checks
(``not_checkable`` otherwise); ``close`` needs a note and a thread nothing
checks, or one marked stale (``checkable`` otherwise); a closed thread takes
no answer (``closed``); a Notice takes none but a withdrawal
(``notice_not_answered``). When two closes meet, the first one stands, and
the verb says so. An answer given on the host reads ``the host``, never the
host's login, in the terminal and in ``osprey requests``.

``show`` prints how a closed thread closed, or what closes an open one:
``a start that lifts the refusal: osprey up -d --build, or osprey requests
answered after a build``, ``the CANOPY host review: accept adds it to the
library, reject closes it``, or ``nothing closes this on its own; a receiver
closes it with a note``.

``osprey requests withdraw ID`` takes down an open Notice, for example in a
deployment with no receiver who could withdraw it from a terminal. It refuses
a person's request: its sender withdraws it.

.. _multi-user-requests-config:

Config keys
===========

Six keys, all optional, under ``config:`` in ``profile.yml``. No preset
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
   * - ``requests.tracker.url``
     - unset
     - The facility's tracker: where a receiver's confirmed draft is posted
       as an issue and where possible duplicates are searched. A GitHub
       repository spelled ``owner/name``, or a GitLab project's ``https://``
       URL (gitlab.com or self-hosted). Unset, **Draft with agent** is not
       offered and no outbound call is made. A malformed value is logged and
       read as unset.
   * - ``requests.tracker.token_env``
     - unset
     - The name of the environment variable that holds the tracker's token.
       The token itself is never written into config.
   * - ``requests.changes.repository``
     - unset
     - The repository that holds the limits file, in the same two forms as
       ``requests.tracker.url``. Unset, no limit change is prepared and no
       outbound call is made. A malformed value is logged and read as unset.
   * - ``requests.changes.token_env``
     - unset
     - The name of the environment variable that holds the repository's
       token. Prepared changes are off until this key and
       ``requests.changes.repository`` are both set; one without the other is
       logged.
   * - ``requests.changes.limits_path``
     - ``facility/limits.yaml``
     - The limits file's path inside the repository. An absolute path or one
       with a ``..`` part is logged and turns prepared changes off.

.. code-block:: yaml

   # profile.yml, under config:
   config:
     requests.tracker.url: https://git.example-facility.org/controls/requests
     requests.tracker.token_env: REQUESTS_TRACKER_TOKEN
     requests.changes.repository: https://git.example-facility.org/controls/deployment
     requests.changes.token_env: LIMITS_REPOSITORY_TOKEN

The requests tracker is not the Feedback tracker (``web.feedback.*``): see
:ref:`feedback-trackers`.

.. _multi-user-requests-draft:

Draft a tracker issue
=====================

With a tracker configured, a receiver can turn an open thread into an issue
on it with **Draft with agent**. The thread stays the record: the issue is a
copy a receiver wrote and confirmed, and a comment or a close on the tracker
does not reach OSPREY.

**Draft.** The receiver may type instructions for the draft, then asks for
it. The terminal sends one completion, with no tools, to the model logbook
composition uses (``logbook.composition.provider``, else the agent's
provider). It carries:

- the request: kind, title, sender, when it was filed, its text and facts;
- the thread's replies;
- the attached session, when there is one, cut to its newest 24,000
  characters, with a line saying when older turns were left out;
- up to five tracker items the record service found like it, by title, state
  and link;
- the receiver's instructions.

The model is told the session is context only: not to quote, link or retell
it, but to state the problem, the facts needed to reproduce it or act on it,
and what the thread settled, in control-room words (channel, setpoint,
readback, limit). It answers a title, a body, labels, and, when one of the listed items reports
the same thing, that item's link. A link the search did not return is
dropped. A failure, an answer that is not a draft, or no answer within 120
seconds shows one line in the dialog, and nothing is posted.

**Confirm.** The dialog shows the draft for editing, with **Confirm**,
**Draft again** and **Discard**. Only **Confirm** sends anything: it records
the title, body and labels the receiver confirmed, and the record service
posts that as an issue on its next pass, once a minute. Until then the
dialog shows ``Posting…`` and ``The record service posts it on its next pass,
once a minute.`` Nothing else is posted: no session,
no transcript, no request text the receiver did not keep in the body, no link
into the deployment. The thread then shows the issue's link, who confirmed
it and when, and **Draft with agent** is no longer offered.

.. figure:: /_static/screenshots/requests_draft_light.png
   :class: only-light
   :figclass: only-light
   :alt: The draft in carol's Requests dialog: an instructions field, the
         proposed title, body and labels for editing, the possible
         duplicates, and Confirm, Draft again and Discard
   :width: 100%

   A tracker draft before it is confirmed.
   Captured with OSPREY |captured_requests_draft|.

.. figure:: /_static/screenshots/requests_draft_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: The draft in carol's Requests dialog: an instructions field, the
         proposed title, body and labels for editing, the possible
         duplicates, and Confirm, Draft again and Discard
   :width: 100%

   A tracker draft before it is confirmed.
   Captured with OSPREY |captured_requests_draft|.

**Use a private tracker.** An issue carries what the receiver confirmed,
which can name logins and machine facts.

**Turn it on.** Set ``requests.tracker.url`` and
``requests.tracker.token_env`` (:ref:`multi-user-requests-config`), export
the token under the variable's name (``REQUESTS_TRACKER_TOKEN`` in the
example) in the shell that runs ``osprey up``, and run ``osprey up``. It
copies the token into ``.env.agent-record.tracker-token`` at the repo root,
mode 0600, which only the agent-record service reads. With the tracker set
and no token in the shell, ``osprey up`` warns ``drafts are not posted to the
tracker: no token in REQUESTS_TRACKER_TOKEN in this shell; export it and run
`osprey up` again`` and starts without **Draft with agent**. Start refuses
while a file every terminal or dispatch worker reads (the env chain or
``.env.users``) sets the variable. The record service searches and posts with
the deployment's proxy and CA bundle variables.

**A failed post.** A tracker that cannot be reached, or answers a server
error, 408 or 429, is retried on the next pass; the thread shows the reason.
Any other refusal, for example a token the tracker rejects, is final: the
thread shows the reason and offers **Draft with agent** again. ``osprey
requests show`` prints the issue's link, or the reason on its ``Issue``
line; ``osprey requests list`` marks a thread with an issue ``issue``. The
reason never holds the token or the tracker's response.

.. _multi-user-requests-changes:

Prepared limit changes
======================

With ``requests.changes`` set, the record service turns a Machine data
request for a value the limits refused into a pull request (GitHub) or merge
request (GitLab) on the repository that holds the limits file. The change
moves one bound of the channel's record to the asked value. A receiver
reviews and merges it, and the next start that follows a build closes the
request ``lifted``.

**What is prepared.** A new Machine data request a start checks: it names a
channel and a numeric asked value, and the limits refused that value at
filing. **Request a limit change** on a refused write fills in all three,
and the agent's ``request_file`` tool and the New request form check the
value against the built limits when the request is filed. The record service
reads the limits file at the tip of the repository's default branch. The
request is preparable when the file holds one record for the channel, the
record states both ``min_value`` and ``max_value`` and does not say
``writable: false``, and the asked value lies above ``max_value`` or below
``min_value``. The bound on that side moves to the asked value. Every other
line of the file is kept as it was, comments included, and the changed
record must pass the facility schema.

The service commits the file to branch ``requests/r-<hash>``, one commit, and
opens a pull or merge request from it to the default branch, titled for
example ``Set max_value of SR:MAG:HCM:02:CURRENT:SP to 14.0``. The body names
the channel, the field, the old and new value, the sender, the request id, and
the request's title and text.

**What is not prepared.** The request records the reason and is answered
like any other request. These reasons are final:

- a channel the limits file does not list, lists twice, or marks
  ``writable: false``;
- a record without both bounds;
- a value the limits file already admits.

One reason is not final: another open request already holds a prepared
change for the channel. The reason names that request. Once it closes, the
other request is tried again against the limits file as it then stands.

A request a start does not check has no prepared change, and neither do
Access, Publish, Environment, Agent and Problem requests. A request a
scenario seeded is left alone and records nothing.

**Turn it on.** Set ``requests.changes.repository`` and
``requests.changes.token_env`` (:ref:`multi-user-requests-config`). Name the
repository the deployment builds its limits from: the deployment repository
itself, or the machine repository when one is mounted. In a machine
repository, set ``requests.changes.limits_path`` to the limits file's path
there. Export the token under the variable's name
(``LIMITS_REPOSITORY_TOKEN`` in the example) in the shell that runs
``osprey up``, and run ``osprey up``. It copies the token into
``.env.agent-record.changes-token`` at the repo root, mode 0600, which only
the agent-record service reads. With the repository set and no token in the
shell, ``osprey up`` warns ``limit changes are not prepared: no token in
LIMITS_REPOSITORY_TOKEN in this shell; export it and run `osprey up` again``
and starts without prepared changes. Start refuses while a file every
terminal or dispatch worker reads (the env chain or ``.env.users``) sets the
variable. The record service checks for new requests once a minute.

**What the token can do.** The service needs it to read the limits file, push
a branch, open a pull or merge request, and comment on and close one. The
service writes only ``requests/r-`` branches and refuses a commit to the
default branch before it calls the forge. The token itself holds whatever
rights the forge grants it; protect the default branch on the forge so that
only reviewed merges reach it.

**What the receiver does.** The request shows the edit, for example
``max_value of SR:MAG:HCM:02:CURRENT:SP: 12 → 14``, offers **Open**,
**Reply** and **Decline**, and reads ``Merge it, then run osprey up -d
--build on the host. The start closes this request.`` The sender sees ``A
change is prepared for the admins to review.``, and beside the link ``Needs
access to the limits repository.``. Once the thread is closed, a change the
record service has not closed yet reads ``Ends with the request. The record
service closes it within a minute if it is still open.`` To answer an open
one:

1. Review and merge the pull or merge request on the forge.
2. Bring the merge into the checkout the deployment builds from. With a
   mounted machine repository, pull it there and commit the new submodule
   commit in the deployment.
3. Run ``osprey up -d --build``. The start closes the request ``lifted``
   (:ref:`multi-user-requests-start`).

**When the request closes.** When the thread closes, the record service
closes a pull or merge request that is still open, with one note naming the
request and the cause: ``declined: <reason>``, ``withdrawn by its sender``,
or ``closed: <note>``. After a start closed it ``lifted``, the note is ``the
built limits admit <value>``, posted only when the pull or merge request is
still open. The branch stays. A pull request that was already closed or
merged is left as it is, and the request records which.

**The forge does not reach OSPREY.** A merge, a close or a comment on the
forge changes nothing on the request. What closes it is the built limits the
deployment starts with. A pull request closed on the forge leaves the request
open; decline it in OSPREY.

**A failed preparation.** A forge that refuses or cannot be reached never
fails the request. The reason is recorded on the request, and the attempt is
retried on the next pass. A failure that repeats the last one is not recorded
again. A limits file that is missing at the default branch's tip, or cannot
be read as a limits file, is recorded the same way and retried until the file
is fixed. The reason never holds the token or the forge's response.

**On the host.** ``osprey requests list`` marks an open request with an open
change ``change prepared``. ``osprey requests show`` prints a ``Change``
line: the pull request's URL with the bound it moves, ``not prepared:`` with
the reason, ``failed:`` with the last failure, or, once closed, what closing
found. The terminal shows the same under **Limit change**.

**Without a repository.** ``osprey requests prepare ID`` makes the same edit
to the limits file in the working tree, the machine repository's when one is
mounted, and prints the git commands that commit it. It runs no git.
``--dry-run`` prints the edit as a diff and writes nothing. Commit the file,
then build and start:

.. code-block:: bash

   osprey requests prepare sp:alice:3f2a9c1e
   git commit -m "Set max_value of SR:MAG:HCM:02:CURRENT:SP to 14.0 (was 12.0)" -- facility/limits.yaml
   osprey up -d --build

``prepare`` refuses a request that is not an open Machine data request,
names no channel or numeric value, asks for a value the limits already admit,
or already has a change the record service prepared
(:ref:`cli-osprey-requests`). A hand edit of the limits file, built and
started, closes the request the same way.

How long a request is kept
==========================

The record removes entries past ``agent_record.retention_days``
(:ref:`agent-record-retention`), but a request is kept as a whole: its entries
stay while it is open, however old they are, and leave together once it
closed more than ``retention_days`` ago. The attached session's entries up to
the filing stay as long as the request does. The archive keeps every day as
before.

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

A facility scenario can carry requests people filed before it starts, open or
closed and with their threads (``requests`` in :doc:`/reference/configuration/scenario-files`).
On a deployment's first start the default scenarios' requests are written as
if each person had sent them. A later ``osprey up`` and ``osprey sim apply``
add none. The demo facility's ``demo-history`` scenario seeds open and
closed requests from ``alice`` and ``bob`` into ``carol``'s list. A seeded
request is marked ``seeded`` in ``osprey requests list``. An open one is
checked as a filed one: bob's seeded **Write access for login bob** closes
``lifted`` on the first start whose built roster gives bob a tier that
writes.
