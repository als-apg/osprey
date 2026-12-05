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
mirror, prepared limit changes and how long the record keeps a request.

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

.. _multi-user-requests-answers:

What each answer does
=====================

An answer, in a terminal or from ``osprey requests``, writes one entry to the
agent record and changes the request's state. Nothing else in the deployment
changes. Two things reach outside OSPREY, both posted by the record service
within a minute: the tracker mirror, when ``requests.mirror.*`` is set
(:ref:`multi-user-requests-mirror`), and the prepared limit change, when
``requests.changes.*`` is set (:ref:`multi-user-requests-changes`).

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 518" role="img" aria-labelledby="rq-answers-title rq-answers-desc">
     <title id="rq-answers-title">What each answer to a request does</title>
     <desc id="rq-answers-desc">Five lanes: the sender's terminal, the agent record, the receiver's terminal or the host command, and, only when configured, a tracker and a limits repository. Filing makes the request waiting; with a tracker the record service opens an issue, and for a Machine data value outside the limits with a limits repository it opens a pull or merge request. A reply joins the thread and reaches nothing outside OSPREY. Accept makes the request accepted and adds a note to the issue. The admin then edits the deployment, runs osprey build and osprey up. Mark live makes it live, adds a note and closes a pull or merge request that is still open. Instead of an acceptance, a decline with a reason or a withdrawal by the sender closes the request, adds a note and closes the pull or merge request.</desc>
     <defs>
       <marker id="rq-answers-arr" viewBox="0 0 8 6" refX="7" refY="3" markerWidth="8" markerHeight="6" orient="auto-start-reverse">
         <polygon points="0,0 8,3 0,6" fill="context-stroke"/>
       </marker>
     </defs>

     <line class="ll" x1="200" y1="56" x2="200" y2="472"/>
     <line class="ll" x1="370" y1="56" x2="370" y2="472"/>
     <line class="ll" x1="540" y1="56" x2="540" y2="472"/>
     <line class="ll" x1="720" y1="56" x2="720" y2="472"/>
     <line class="ll" x1="880" y1="56" x2="880" y2="472"/>

     <rect class="nb" x="130" y="16" width="140" height="40" rx="6"/>
     <text class="tn" x="200" y="34" text-anchor="middle">sender's terminal</text>
     <text class="ts" x="200" y="48" text-anchor="middle">files, withdraws</text>
     <rect class="nb-foc" x="300" y="16" width="140" height="40" rx="6"/>
     <text class="tn" x="370" y="34" text-anchor="middle">agent record</text>
     <text class="ts" x="370" y="48" text-anchor="middle">the request's state</text>
     <rect class="nb" x="470" y="16" width="140" height="40" rx="6"/>
     <text class="tn" x="540" y="34" text-anchor="middle">receiver's terminal</text>
     <text class="ts" x="540" y="48" text-anchor="middle">or osprey requests</text>
     <rect class="nb-ext" x="655" y="16" width="130" height="40" rx="6" style="stroke-dasharray: 4 3"/>
     <text class="tn" x="720" y="34" text-anchor="middle">tracker</text>
     <text class="ts" x="720" y="48" text-anchor="middle">requests.mirror.*</text>
     <rect class="nb-ext" x="815" y="16" width="130" height="40" rx="6" style="stroke-dasharray: 4 3"/>
     <text class="tn" x="880" y="34" text-anchor="middle">limits repository</text>
     <text class="ts" x="880" y="48" text-anchor="middle">requests.changes.*</text>

     <!-- file -->
     <text class="tn" x="20" y="101">File</text>
     <line class="e" x1="200" y1="97" x2="326" y2="97" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="265" y="91" text-anchor="middle">files it</text>
     <rect class="nb-foc" x="328" y="82" width="84" height="30" rx="5"/>
     <text class="tn" x="370" y="101" text-anchor="middle">waiting</text>
     <line class="e e-dash" x1="412" y1="90" x2="718" y2="90" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="630" y="85" text-anchor="middle">issue opened</text>
     <line class="e e-dash" x1="412" y1="105" x2="878" y2="105" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="800" y="100" text-anchor="middle">Machine data: PR/MR</text>

     <!-- reply -->
     <text class="tn" x="20" y="154">Reply</text>
     <line class="e" x1="200" y1="150" x2="326" y2="150" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="265" y="144" text-anchor="middle">reply</text>
     <line class="e" x1="540" y1="150" x2="414" y2="150" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="477" y="144" text-anchor="middle">reply</text>
     <rect class="nb-in" x="328" y="136" width="84" height="28" rx="5"/>
     <text class="tn" x="370" y="154" text-anchor="middle">thread</text>
     <text class="ta" x="800" y="153" text-anchor="middle">nothing outside OSPREY</text>

     <!-- accept -->
     <text class="tn" x="20" y="209">Accept</text>
     <line class="e" x1="540" y1="195" x2="414" y2="195" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="477" y="190" text-anchor="middle">accept</text>
     <rect class="nb" x="328" y="185" width="84" height="40" rx="5"/>
     <text class="tn" x="370" y="209" text-anchor="middle">accepted</text>
     <line class="e e-dash" x1="412" y1="209" x2="718" y2="209" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="630" y="204" text-anchor="middle">note</text>

     <!-- the admin's change -->
     <text class="tn" x="20" y="262">Admin's change</text>
     <rect class="nb-st" x="462" y="244" width="156" height="28" rx="5"/>
     <text class="ts" x="540" y="261" text-anchor="middle">edit · osprey build · up</text>

     <!-- mark live -->
     <text class="tn" x="20" y="316">Mark live</text>
     <line class="e" x1="540" y1="302" x2="414" y2="302" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="477" y="297" text-anchor="middle">mark live</text>
     <rect class="nb-st" x="328" y="292" width="84" height="40" rx="5"/>
     <text class="tn" x="370" y="316" text-anchor="middle">live</text>
     <line class="e e-dash" x1="412" y1="316" x2="718" y2="316" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="630" y="311" text-anchor="middle">note</text>
     <line class="e e-dash" x1="412" y1="328" x2="878" y2="328" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="800" y="324" text-anchor="middle">closed if open</text>

     <line class="divider" x1="20" y1="350" x2="940" y2="350"/>
     <rect class="mask" x="16" y="337" width="104" height="11"/>
     <text class="te" x="20" y="345">INSTEAD OF ACCEPT</text>

     <!-- decline -->
     <text class="tn" x="20" y="394">Decline</text>
     <line class="e" x1="540" y1="380" x2="414" y2="380" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="477" y="375" text-anchor="middle">decline, reason</text>
     <rect class="nb-st" x="328" y="370" width="84" height="40" rx="5"/>
     <text class="tn" x="370" y="394" text-anchor="middle">declined</text>
     <line class="e e-dash" x1="412" y1="394" x2="718" y2="394" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="630" y="389" text-anchor="middle">note, reason</text>
     <line class="e e-dash" x1="412" y1="406" x2="878" y2="406" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="800" y="402" text-anchor="middle">closed, note</text>

     <!-- withdraw -->
     <text class="tn" x="20" y="449">Withdraw</text>
     <line class="e" x1="200" y1="445" x2="326" y2="445" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="265" y="439" text-anchor="middle">withdraw</text>
     <rect class="nb-st" x="328" y="431" width="84" height="28" rx="5"/>
     <text class="tn" x="370" y="449" text-anchor="middle">withdrawn</text>
     <line class="e e-dash" x1="412" y1="438" x2="718" y2="438" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="630" y="433" text-anchor="middle">note</text>
     <line class="e e-dash" x1="412" y1="452" x2="878" y2="452" marker-end="url(#rq-answers-arr)"/>
     <text class="ta" x="800" y="448" text-anchor="middle">closed, note</text>

     <line class="e e-dash" x1="20" y1="492" x2="52" y2="492"/>
     <text class="ts" x="60" y="495">only with that lane configured; the record service posts within a minute</text>
     <text class="ts" x="60" y="509">PR/MR: a pull or merge request, for a Machine data value the limits exclude</text>
   </svg>
   </div>

In a receiver's terminal, a waiting request offers **Reply**, **Decline** and
**Accept**, and its foot says what **Accept** tells the sender:

.. figure:: /_static/screenshots/requests_answer_light.png
   :class: only-light
   :figclass: only-light
   :alt: bob's waiting Access request for the Bluesky panel as carol sees
         it: its facts and text, the sentence "Accept tells the sender it will
         be granted. The roster edit and the rebuild are yours.", a reply
         field, and Reply, Decline and Accept
   :width: 100%

   carol's view of bob's waiting Access request.
   Captured with OSPREY |captured_requests_answer|.

.. figure:: /_static/screenshots/requests_answer_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: bob's waiting Access request for the Bluesky panel as carol sees
         it: its facts and text, the sentence "Accept tells the sender it will
         be granted. The roster edit and the rebuild are yours.", a reply
         field, and Reply, Decline and Accept
   :width: 100%

   carol's view of bob's waiting Access request.
   Captured with OSPREY |captured_requests_answer|.

Each kind
---------

A reply joins the thread and goes nowhere else. A decline needs a reason. The
rest depends on the kind:

.. list-table::
   :header-rows: 1
   :widths: 15 20 27 18 20

   * - Kind
     - Accept means
     - What the admin then does
     - What marks it live
     - Outside OSPREY
   * - Publish
     - The screen will be shared.
     - From a CANOPY share: review the push on the host and accept it there
       (:doc:`/how-to/web-terminal/canopy-library`), commit the library,
       ``osprey build``, ``osprey up``. A Publish request filed from the form
       or by the agent carries no screens; add them by hand.
     - **Mark live**, after the rebuild.
     - Tracker issue and notes. No pull or merge request.
   * - Access
     - The access will be granted.
     - Edit the roster or the tier file, ``osprey build``, ``osprey up``.
     - **Mark live**.
     - Tracker issue and notes.
   * - Machine data: a write the limits refused for a bound, an unlisted
       channel or a read-only one
     - The value will be admitted. While a prepared change is open the
       terminal offers no **Accept**: merging it is the answer.
     - Merge the prepared change (a value outside the bounds), or edit the
       limits file, for example with ``osprey requests prepare ID``, and
       commit; then ``osprey build`` and ``osprey up -d``.
     - The start, once the built limits admit the value
       (:ref:`multi-user-requests-live-at-start`).
     - Tracker issue and notes. A pull or merge request on the limits
       repository, closed with a note on decline, withdraw or live.
   * - Machine data: anything else, for example a refused step size
     - The data will be added.
     - Edit the facility data, ``osprey build``, ``osprey up``.
     - **Mark live**.
     - Tracker issue and notes.
   * - Environment
     - The package or setting will be added.
     - Edit the profile, ``osprey build``, ``osprey up``.
     - **Mark live**.
     - Tracker issue and notes.
   * - Problem
     - The problem is confirmed and being worked on.
     - Nothing in OSPREY. Fix it where it is.
     - **Mark live**: the problem is fixed.
     - One filed from the form is a Feedback record with the session context
       its sender attached, and is never copied to the tracker. One the agent
       filed is mirrored.
   * - Agent
     - The answer is confirmed wrong and being looked at.
     - Nothing in OSPREY. Fix the cause.
     - **Mark live**: the cause is fixed.
     - Tracker issue, with the answer's text and tool call, and notes.
   * - Notice
     - No **Accept**, **Decline** or **Mark live**.
     - —
     - Nothing. A receiver or ``osprey requests withdraw ID`` withdraws it;
       it closes 30 days after it was posted.
     - Tracker issue; a note when it is withdrawn or closed.

A Machine data request for a value outside the limits, with a limits
repository and without one:

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 285" role="img" aria-labelledby="rq-limits-title rq-limits-desc">
     <title id="rq-limits-title">A Machine data request for a value outside the limits</title>
     <desc id="rq-limits-desc">With a limits repository: the request is filed from a refused write and waits; within a minute the record service opens a pull or merge request; the receiver opens it, reviews and merges it on the forge; the host pulls, runs osprey build and osprey up -d; the start marks the request live. A decline or a withdrawal instead closes the pull or merge request with a note. Without a repository: osprey requests prepare edits the limits file, the admin commits it, runs osprey build and osprey up -d, and the start marks the request live.</desc>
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
     <text class="ts" x="102" y="74" text-anchor="middle">from a refused write</text>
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
     <text class="ts" x="669" y="74" text-anchor="middle">pull, osprey build,</text>
     <text class="ts" x="669" y="85" text-anchor="middle">osprey up -d</text>
     <rect class="nb-st" x="776" y="36" width="164" height="56" rx="6"/>
     <text class="tn" x="858" y="58" text-anchor="middle">live</text>
     <text class="ts" x="858" y="74" text-anchor="middle">marked by the start</text>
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
     <text class="ts" x="102" y="254" text-anchor="middle">waiting</text>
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
     <text class="ts" x="669" y="254" text-anchor="middle">osprey build,</text>
     <text class="ts" x="669" y="265" text-anchor="middle">osprey up -d</text>
     <rect class="nb-st" x="776" y="216" width="164" height="56" rx="6"/>
     <text class="tn" x="858" y="238" text-anchor="middle">live</text>
     <text class="ts" x="858" y="254" text-anchor="middle">marked by the start</text>
   </svg>
   </div>

Either way the start that runs with limits admitting the value marks the
request live; the forge itself answers nothing (:ref:`multi-user-requests-changes`).

A Publish request from a CANOPY share, answered on the host:

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 196" role="img" aria-labelledby="rq-publish-title rq-publish-desc">
     <title id="rq-publish-title">A Publish request from a CANOPY share</title>
     <desc id="rq-publish-desc">A user asks the agent to share a screen and confirms. That files two records: a CANOPY push request with the screens in the user's data, and a waiting Publish request in the Requests list. On the host the admin runs canopy.push show to review, then canopy.push accept, which writes the screens into the library and accepts the Publish request. The admin commits the library and rebuilds, then marks the request live. Instead of accepting, canopy.push reject declines the Publish request with the reason.</desc>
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

     <rect class="nb" x="20" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="90" y="62" text-anchor="middle">share</text>
     <text class="ts" x="90" y="78" text-anchor="middle">user asks the agent,</text>
     <text class="ts" x="90" y="90" text-anchor="middle">confirms the push</text>
     <rect class="nb-foc" x="176" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="246" y="62" text-anchor="middle">two records</text>
     <text class="ts" x="246" y="78" text-anchor="middle">push request: screens</text>
     <text class="ts" x="246" y="90" text-anchor="middle">Publish request: waiting</text>
     <rect class="nb" x="332" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="402" y="62" text-anchor="middle">review</text>
     <text class="ts" x="402" y="78" text-anchor="middle">canopy.push show,</text>
     <text class="ts" x="402" y="90" text-anchor="middle">on the host</text>
     <rect class="nb" x="488" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="558" y="62" text-anchor="middle">accept</text>
     <text class="ts" x="558" y="78" text-anchor="middle">canopy.push accept:</text>
     <text class="ts" x="558" y="90" text-anchor="middle">library + accepted</text>
     <rect class="nb" x="644" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="714" y="62" text-anchor="middle">rebuild</text>
     <text class="ts" x="714" y="78" text-anchor="middle">commit the library,</text>
     <text class="ts" x="714" y="90" text-anchor="middle">osprey build, up</text>
     <rect class="nb-st" x="800" y="40" width="140" height="60" rx="6"/>
     <text class="tn" x="870" y="62" text-anchor="middle">live</text>
     <text class="ts" x="870" y="78" text-anchor="middle">Mark live, in the</text>
     <text class="ts" x="870" y="90" text-anchor="middle">terminal or host</text>
     <rect class="nb-st" x="332" y="138" width="296" height="44" rx="6"/>
     <text class="tn" x="480" y="157" text-anchor="middle">reject</text>
     <text class="ts" x="480" y="172" text-anchor="middle">canopy.push reject: request declined, reason</text>
   </svg>
   </div>

Answer a share on the host: ``canopy.push accept`` and ``canopy.push reject``
answer its Publish request. An answer in the terminal does not touch the
pending push. After a decline or a withdrawal there, reject the push on the
host too, or it can still be accepted into the library.

Answer from the host
====================

``osprey requests`` reads and answers requests from the deploy host
(:ref:`cli-osprey-requests`):

.. code-block:: bash

   osprey requests list --state waiting
   osprey requests show sp:alice:3f2a9c1e
   osprey requests decline sp:alice:3f2a9c1e --reason "Use the test lane"
   osprey requests notice "Beam studies Tuesday" --text "No writes 08:00-16:00."

The host has a receiver's rights. Its answers follow a receiver's rules in the
terminal: a decline needs a reason, ``live`` follows an acceptance, a Notice
is not answered (``notice_not_answered``), and when two answers meet the
first one stands. One
difference: the host may accept and mark live a request whose prepared limit
change is still open (:ref:`multi-user-requests-changes`). The sender sees the
answer marked as given on the host.

``osprey requests withdraw ID`` takes down an open Notice, for example in a
deployment with no receiver who could withdraw it from a terminal. It refuses
a person's request: its sender withdraws it.

Accepting a request changes nothing in the deployment
(:ref:`multi-user-requests-answers`). Make the change with the usual tools,
rebuild, then mark the request live.

.. _multi-user-requests-live-at-start:

A Machine data request goes live at start
-----------------------------------------

After a detached ``osprey up`` or an ``osprey restart`` succeeds, the host
reads the built limits, ``data/channel_limits.json`` in ``build/``: the limits
the started stack enforces. Each waiting or accepted Machine data request
whose asked value now lies on or between its channel's ``min_value`` and
``max_value`` is marked accepted, if it still waits, and live. That covers a
request filed from a write the limits refused for a bound, an unlisted
channel or a read-only one, and one filed without a refusal. A request filed
from a refused step size is answered by hand. The answers are
the host's. Each prints one line naming the request, the value and the
channel.

``osprey build`` writes the built limits from ``facility/limits.yaml``, or
from the mounted machine repository's (:doc:`/how-to/describe-your-facility`).
How that file came to admit the value does not matter: a merged prepared
change (:ref:`multi-user-requests-changes`), ``osprey requests prepare``, or a
hand edit. An edit answers nothing until it is built. A request a scenario
seeded is not answered. A failure prints one warning naming
``osprey requests answered`` and does not fail the start.
``osprey requests answered`` runs the same check on demand.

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
   * - ``requests.changes.repository``
     - unset
     - The repository that holds the limits file, in the same two forms as
       ``requests.mirror.tracker``. Unset, no limit change is prepared and no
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
     requests.mirror.tracker: https://git.example-facility.org/controls/requests
     requests.mirror.token_env: REQUESTS_TRACKER_TOKEN
     requests.changes.repository: https://git.example-facility.org/controls/deployment
     requests.changes.token_env: LIMITS_REPOSITORY_TOKEN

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
with who gave it, when and the reason. The mirror notes the state it finds
once a minute, so an acceptance and a live within the same minute post one
note. Thread replies are not posted.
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

.. _multi-user-requests-changes:

Prepared limit changes
======================

With ``requests.changes`` set, the record service turns a Machine data request
for a value the limits exclude into a pull request (GitHub) or merge request
(GitLab) on the repository that holds the limits file. The change moves one
bound of the channel's record to the asked value. A receiver reviews and
merges it, and the next start marks the request live.

**What is prepared.** A new Machine data request that names a channel and
carries a numeric asked value. **Request a limit change** on a refused write
fills in both, and the agent's ``request_file`` tool requires both for such a
request. The record service reads the limits file at the tip of the
repository's default branch. The request is preparable when the file holds
one record for the channel, the record states both ``min_value`` and
``max_value`` and does not say ``writable: false``, and the asked value lies
above ``max_value`` or below ``min_value``. The bound on that side moves to
the asked value. Every other line of the file is kept as it was, comments
included, and the changed record must pass the facility schema.

The service commits the file to branch ``requests/r-<hash>``, one commit, and
opens a pull or merge request from it to the default branch, titled for
example ``Set max_value of SR:MAG:HCM:02:CURRENT:SP to 14.0``. The body names
the channel, the field, the old and new value, the sender, the request id, and
the request's title and text.

**What is not prepared.** The request records the reason and is answered
like any other request. These reasons are final:

- no channel or no numeric asked value, for example a channel to add to the
  limits;
- a channel the limits file does not list, lists twice, or marks
  ``writable: false``;
- a record without both bounds;
- a value the limits already admit.

One reason is not final: another waiting or accepted request already holds a
prepared change for the channel. The reason names that request. Once it is
declined, withdrawn or live, the waiting request is tried again against the
limits file as it then stands.

Access, Publish, Environment, Agent and Problem requests have no prepared
change. A request a scenario seeded is left alone and records nothing.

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
**Reply** and **Decline**, and reads ``Merge it, then run osprey build and
osprey up -d on the host. The start marks this request live.`` A terminal refuses **Accept** and **Mark live** on
it while the change is open (HTTP 409, ``change_prepared``); the host command
does not. To answer it:

1. Review and merge the pull or merge request on the forge.
2. Bring the merge into the checkout the deployment builds from. With a
   mounted machine repository, pull it there and commit the new submodule
   commit in the deployment.
3. Run ``osprey build`` and ``osprey up -d``. The start marks the request
   live (:ref:`multi-user-requests-live-at-start`).

.. figure:: /_static/screenshots/requests_change_light.png
   :class: only-light
   :figclass: only-light
   :alt: alice's Machine data request for HCM02 as carol sees it: the
         channel, the attempted value 14, a Limit change section with the
         edit max_value 12 to 14 and the next step, and Reply, Decline and
         Open
   :width: 100%

   carol's view of a Machine data request with a prepared limit change.
   Captured with OSPREY |captured_requests_change|.

.. figure:: /_static/screenshots/requests_change_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: alice's Machine data request for HCM02 as carol sees it: the
         channel, the attempted value 14, a Limit change section with the
         edit max_value 12 to 14 and the next step, and Reply, Decline and
         Open
   :width: 100%

   carol's view of a Machine data request with a prepared limit change.
   Captured with OSPREY |captured_requests_change|.

**When the request closes.** When a receiver declines the request, its
sender withdraws it, or it goes live, the record service closes a pull or
merge request that is still open, with a note naming the request. A decline's
note adds who declined it and the reason; a live request's note says the
deployed limits admit the asked value when the start marked it live, and
names who marked it when a person did. The branch stays. A pull request that
was already closed or merged is left as it is, and the request records which.

**The forge does not reach OSPREY.** A merge, a close or a comment on the
forge changes nothing on the request. What answers it is the built limits the
deployment starts with. A pull request closed on the forge leaves the request
waiting; decline it in OSPREY.

**A failed preparation.** A forge that refuses or cannot be reached never
fails the request. The reason is recorded on the request, and the attempt is
retried on the next pass. A failure that repeats the last one is not recorded
again. A limits file that is missing at the default branch's tip, or cannot
be read as a limits file, is recorded the same way and retried until the file
is fixed. The reason never holds the token or the forge's response.

**On the host.** ``osprey requests list`` marks a waiting request with an
open change ``change prepared``. ``osprey requests show`` prints a ``Change``
line: the pull request's URL with the bound it moves, ``not prepared:`` with
the reason, ``failed:`` with the last failure, or, once closed, what closing
found. The terminal shows the same under **Limit change**.

**Without a repository.** ``osprey requests prepare ID`` makes the same edit
to the limits file in the working tree, the machine repository's when one is
mounted, and prints the git commands that commit it. It runs no git.
``--dry-run`` prints the edit as a diff and writes nothing. Commit the file,
then run ``osprey build`` and ``osprey up -d``:

.. code-block:: bash

   osprey requests prepare sp:alice:3f2a9c1e
   git commit -m "Set max_value of SR:MAG:HCM:02:CURRENT:SP to 14.0 (was 12.0)" -- facility/limits.yaml
   osprey build
   osprey up -d

``prepare`` refuses a request that is not a waiting Machine data request,
names no channel or numeric value, asks for a value the limits already admit,
or, with ``requests.changes.repository`` set, already has a prepared change
(:ref:`cli-osprey-requests`). A hand edit of the limits file, built and
started, answers the request the same way.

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
