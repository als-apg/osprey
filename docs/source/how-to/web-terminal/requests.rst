.. _how-to-requests:

File and Follow Requests
========================

A **request** asks the people who run the deployment for something only they
can change: write access, a channel in the limits, a Python package, a panel
shipped to every login, a fix for something broken. They are the deployment
admins, the receivers. They read each request in their own terminal and
answer it there.

A request is a thread. It is ``open`` while it waits and ``closed`` once it is
done, declined or taken back. A closed thread says in one line how it closed.

Requests exist in a terminal behind a login. A terminal with no signed-in
person shows no **Requests** row and offers no request anywhere. The people
who run the deployment set Requests up in :ref:`multi-user-requests`.

The Requests row
----------------

The **Requests** row sits in the footer of the sidebar. Its badge counts what
is new for you. **Requests** opens a dialog with a list on the left and the
selected request on the right.

.. figure:: /_static/screenshots/requests_row_light.png
   :class: only-light
   :figclass: only-light
   :alt: The sidebar footer with the Requests row and its badge
   :width: 100%

   The **Requests** row with one new item.
   Captured with OSPREY |captured_requests_row|.

.. figure:: /_static/screenshots/requests_row_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: The sidebar footer with the Requests row and its badge
   :width: 100%

   The **Requests** row with one new item.
   Captured with OSPREY |captured_requests_row|.

Your list holds the requests you filed, under **Open** and **Closed**, and
every Notice still posted under **Notices**. A deployment admin's list holds
every request in the deployment. Each row shows the kind, the title, its age
and its state, and a mark while it has something you have not opened.
Opening the request clears the mark.

.. figure:: /_static/screenshots/requests_dialog_light.png
   :class: only-light
   :figclass: only-light
   :alt: The Requests dialog: the list grouped under Open, Closed and
         Notices on the left, the selected request on the right
   :width: 100%

   The Requests dialog.
   Captured with OSPREY |captured_requests_dialog|.

.. figure:: /_static/screenshots/requests_dialog_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: The Requests dialog: the list grouped under Open, Closed and
         Notices on the left, the selected request on the right
   :width: 100%

   The Requests dialog.
   Captured with OSPREY |captured_requests_dialog|.

Where a request is filed from
-----------------------------

Every route opens the same form in the Requests dialog. The form shows the
kind, a title, a text, a list headed **Sent with the request**, and the
**Attach this session** switch.

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Where
     - Kind
     - What is filled in
   * - **New request** at the head of the Requests dialog
     - You pick
     - Nothing. Pick one of **Publish**, **Access**, **Machine data**,
       **Environment** or **Problem**; each has a one-line hint. Where your
       login writes nothing, **Access** offers a **Write access for this
       login** switch; turned on, the request is titled
       ``Write access for login <you>``.
   * - **Request access** on a tool call the terminal refused
     - Access
     - Offered when your tier does not allow the call. A write refused
       because your login writes nothing opens the form with **Write access
       for this login** on; the agent can still try such a write, for
       example Python run in write mode. Any other refusal fills in the
       refused call.
   * - **Request a limit change** on a write the limits refused
     - Machine data
     - The channel and the value you asked for. On a channel the limits do
       not hold, the button reads **Request this channel**.
   * - **Request a change** beside a safety switch or a code-review setting
       that only a deployment admin can change
     - Environment
     - The setting and the value you asked for.
   * - **Report this answer** in the right-click menu of a finished agent
       answer
     - Agent
     - The answer's text and its tool call.
   * - Asking the agent to share a CANOPY screen
     - Publish
     - The screen's name. The screens themselves travel in a CANOPY push
       request (:doc:`canopy-library`).
   * - Asking the agent to file one, or saying yes when it offers to
     - Any but Notice
     - What the agent wrote. It offers a request when you need something only
       a deployment admin can change, and it shows you the whole request to
       confirm before it files, every time. Asked for write access, it files
       the same request as **Write access for this login**, under the same
       title, and puts no channel, value or tier in it.

A refusal for any other reason offers no request: a write you were asked to
approve, a call that can be retried, a scheduled run.

Where Requests are on, the sidebar has no **Feedback** row. Report a problem
with **New request → Problem** (:doc:`send-feedback`).

If the same request is already open, the form says so and files nothing.

Attach this session
-------------------

The form's **Attach this session (recommended)** switch is on by default once
the session has a conversation. Under it the form says ``Admins can read this
session up to now.``, then ``Your login, attached by the server.``

.. figure:: /_static/screenshots/requests_form_attach_light.png
   :class: only-light
   :figclass: only-light
   :alt: The request form with a title, a text, the Sent with the request
         list and the Attach this session switch turned on
   :width: 100%

   The form with **Attach this session** on.
   Captured with OSPREY |captured_requests_form_attach|.

.. figure:: /_static/screenshots/requests_form_attach_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: The request form with a title, a text, the Sent with the request
         list and the Attach this session switch turned on
   :width: 100%

   The form with **Attach this session** on.
   Captured with OSPREY |captured_requests_form_attach|.

Attaching copies nothing. It lets the deployment admins read this one
session, the one you filed from, through the request. They read it up to the
moment you filed: what you and the agent wrote, and how many tool calls the
agent made. Nothing you do in the session afterwards is shown. Nobody else
can read it through the request.

With the switch off, the request carries no session. Where there is no
session yet, the switch is greyed out and the form says ``No session yet.``
A request the agent files for you, from a place that shows no switch,
carries no session.

What is sent
------------

The request carries its kind, its title, its text and the items listed under
**Sent with the request**. The server adds your login; you do not type it.
Nothing else from your session goes with it; an attached session is read in
place, not copied. A **Report this answer** request carries ``This answer's
text and its tool call. Nothing else from the conversation is sent.``

Only you and the deployment admins read your requests. Filing posts nothing
to an issue tracker.

What the states mean
--------------------

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 300" role="img" aria-labelledby="requests-states-title requests-states-desc">
     <title id="requests-states-title">The two states of a request and how it closes</title>
     <desc id="requests-states-desc">A filed request is open. It closes in one of four ways: a start lifts the refusal it asked about; the CANOPY review on the host accepts or rejects the share; a deployment admin declines it with a reason or closes it with a note; or you withdraw it. The first two are events the deployment observes; the last two are decisions a person makes. A closed request says in one line how it closed.</desc>
     <defs>
       <marker id="requests-states-arr" viewBox="0 0 8 6" refX="7" refY="3" markerWidth="8" markerHeight="6" orient="auto-start-reverse">
         <polygon points="0,0 8,3 0,6" fill="context-stroke"/>
       </marker>
     </defs>
     <path class="e" d="M200,136 H260 V40 H700 V136 H756" fill="none" marker-end="url(#requests-states-arr)"/>
     <path class="e" d="M260,136 V96 H700" fill="none"/>
     <path class="e e-dash" d="M260,136 V176 H700 V136" fill="none"/>
     <path class="e e-dash" d="M260,136 V232 H700 V136" fill="none"/>

     <rect class="mask" x="352" y="34" width="256" height="12" rx="2"/>
     <text class="ta" x="480" y="43" text-anchor="middle">a start lifts the refusal · lifted</text>
     <rect class="mask" x="314" y="90" width="332" height="12" rx="2"/>
     <text class="ta" x="480" y="99" text-anchor="middle">the CANOPY host review · added to the library, rejected</text>
     <rect class="mask" x="314" y="170" width="332" height="12" rx="2"/>
     <text class="ta" x="480" y="179" text-anchor="middle">an admin declines (reason) or closes (note)</text>
     <rect class="mask" x="384" y="226" width="192" height="12" rx="2"/>
     <text class="ta" x="480" y="235" text-anchor="middle">you withdraw it · withdrawn</text>

     <rect class="mask" x="40" y="108" width="160" height="56" rx="6"/>
     <rect class="nb-foc" x="40" y="108" width="160" height="56" rx="6"/>
     <text class="tn" x="120" y="132" text-anchor="middle">open</text>
     <text class="ts" x="120" y="148" text-anchor="middle">filed, replies both ways</text>
     <rect class="mask" x="760" y="108" width="160" height="56" rx="6"/>
     <rect class="nb-st" x="760" y="108" width="160" height="56" rx="6"/>
     <text class="tn" x="840" y="132" text-anchor="middle">closed</text>
     <text class="ts" x="840" y="148" text-anchor="middle">one line says how</text>

     <line class="e" x1="40" y1="276" x2="80" y2="276"/>
     <text class="ta" x="88" y="279">the deployment observes it</text>
     <line class="e e-dash" x1="300" y1="276" x2="340" y2="276"/>
     <text class="ta" x="348" y="279">a person decides</text>
   </svg>
   </div>

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - State
     - Meaning
   * - ``open``
     - Filed and not closed yet. Either side can reply; the reply joins the
       thread. **Withdraw** takes it back.
   * - ``closed``
     - Done, declined or taken back. The thread ends with one entry saying
       how. A close nobody wrote is one line, for example
       ``Lifted by a start · login alice may now write`` or
       ``Withdrawn by alice``. An admin's decline or close is their message,
       headed ``Declined by carol`` or ``Closed by carol``, with the reason or
       note under it. An answer given on the deploy host reads ``the host``,
       for example ``Closed by the host``. Under the thread:
       ``Closed threads take no reply. File a new request instead.``

The first close stands. An admin who closes a request someone else already
closed is told so, and the dialog shows the request as it stands.

What closes a request
---------------------

Some requests close on their own, when the deployment can see the change in
place. The others are closed by a deployment admin. An open request says
which, for example ``A start closes this when the limits admit the asked
value.``, ``A start closes this when login alice may write.`` or ``Nothing
closes this on its own.``

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Request
     - What closes it
   * - Machine data from a write the limits refused for its range, or for a
       channel they do not hold or mark not writable, with the value you
       asked for
     - The next start whose built limits admit the value. It closes with
       ``Lifted by a start · the limits now admit <value> on <channel>``.
   * - Access for write access on your login, from the form's switch, from
       **Request access** on a write your login may not make, or from the
       agent
     - The next start whose built roster gives your login a tier that
       writes. It closes with ``Lifted by a start · login <you> may now
       write``. Filed twice, from two places, it is one request. A login whose
       tier in the deployment already writes cannot file it: ``This login
       already writes.``
   * - Publish for a CANOPY screen sent in a push
     - The CANOPY review on the host: accept closes it ``Added to the library
       in the host review``, reject closes it ``Rejected in the host review``.
   * - Everything else: a step-size or limits-database refusal, a limit
       request without a value, access refused in a read-only run or for an
       unknown owner, write access for a login whose tier is decided at
       sign-in, a share with no push, Environment, Agent, Problem, any other
       request typed into the form
     - A deployment admin, with a note. The request says
       ``Nothing closes this on its own.``

A start is a build and start of the deployment by its admins
(:ref:`multi-user-requests-answers`). It checks every open request it can and
closes the ones whose refusal it lifted. One it cannot lift stays open.

A deployment admin can also close any request early: **Decline** with a
reason on a request a start or the host review checks, **Close request** with
a note on any other. You can **Withdraw** your own request while it is open.

.. figure:: /_static/screenshots/requests_answer_light.png
   :class: only-light
   :figclass: only-light
   :alt: An open request as its sender sees it: the line saying what
         closes it, the thread with a reply, a reply field and Withdraw
   :width: 100%

   An open request with a reply in its thread, as its sender sees it.
   Captured with OSPREY |captured_requests_answer|.

.. figure:: /_static/screenshots/requests_answer_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: An open request as its sender sees it: the line saying what
         closes it, the thread with a reply, a reply field and Withdraw
   :width: 100%

   An open request with a reply in its thread, as its sender sees it.
   Captured with OSPREY |captured_requests_answer|.

.. figure:: /_static/screenshots/requests_closed_light.png
   :class: only-light
   :figclass: only-light
   :alt: A closed request: the CLOSED chip, the line saying how it closed,
         and no reply field
   :width: 100%

   A closed request and the line saying how it closed.
   Captured with OSPREY |captured_requests_closed|.

.. figure:: /_static/screenshots/requests_closed_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: A closed request: the CLOSED chip, the line saying how it closed,
         and no reply field
   :width: 100%

   A closed request and the line saying how it closed.
   Captured with OSPREY |captured_requests_closed|.

What the admins see
-------------------

A deployment admin reads the request, its thread, and the attached session
under **Attached session**, with ``Admins can read this session up to the
filing.`` The section is collapsed; opening it shows the turns. A request
filed from the form or a button without one says ``No session attached.``; a
request the agent filed shows no session section.

.. figure:: /_static/screenshots/requests_session_light.png
   :class: only-light
   :figclass: only-light
   :alt: A Problem request as a deployment admin sees it, with the
         Attached session section opened on the session's turns
   :width: 100%

   An attached session in an admin's dialog.
   Captured with OSPREY |captured_requests_session|.

.. figure:: /_static/screenshots/requests_session_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: A Problem request as a deployment admin sees it, with the
         Attached session section opened on the session's turns
   :width: 100%

   An attached session in an admin's dialog.
   Captured with OSPREY |captured_requests_session|.

Where the deployment has an issue tracker, an admin can turn a request into a
tracker issue with **Draft with agent**. An agent drafts the issue from the
thread and the attached session; the admin edits it and confirms. Only the
confirmed title, text and labels are posted; the session is never posted.
Your request then shows the issue's link. The admins' side is in
:ref:`multi-user-requests`.

.. figure:: /_static/screenshots/requests_draft_light.png
   :class: only-light
   :figclass: only-light
   :alt: A proposed tracker issue in the Requests dialog, with its title,
         text and labels, and Confirm, Draft again and Discard
   :width: 100%

   A drafted issue waiting for the admin's Confirm.
   Captured with OSPREY |captured_requests_draft|.

.. figure:: /_static/screenshots/requests_draft_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: A proposed tracker issue in the Requests dialog, with its title,
         text and labels, and Confirm, Draft again and Discard
   :width: 100%

   A drafted issue waiting for the admin's Confirm.
   Captured with OSPREY |captured_requests_draft|.

A prepared limit change
-----------------------

A deployment can prepare the limit change a Machine data request asks for: a
pull or merge request on the repository that holds the limits, moving the one
bound that excludes your value (:ref:`multi-user-requests-changes`). The
request then has a **Limit change** section with the edit, for example
``max_value of SR:MAG:HCM:02:CURRENT:SP: 12 → 14``, and the next step.

- **As the sender** you read ``A change is prepared for the admins to
  review.`` and a link to it, marked ``Needs access to the limits
  repository.`` ``Withdraw also closes the prepared change.``
- **As a deployment admin** the request offers **Open**, **Reply** and
  **Decline**, and reads ``Merge it, then run osprey up -d --build on the
  host. The start closes this request.`` **Decline** closes the change with
  your reason.
- **Once the request is closed**, a change still open reads ``Ends with the
  request. The record service closes it within a minute if it is still
  open.``

When no change can be prepared, the section says why, for example
``No change prepared: the record for SR:VAC:ION-PUMP:01:VOLTAGE:SP marks it
not writable``. When an attempt failed, it
reads ``No change prepared yet:`` with the reason and ``Retried every
minute.``

How a reply arrives
-------------------

A reply in your request, or its closing by someone else:

- adds one to the badge on the **Requests** row,
- adds one to the count in the browser tab's title,
- marks the request's row until you open it,
- with **Desktop notifications** ticked in the Agent pane's ⋯ menu, sends a
  desktop notification while the page is hidden:
  ``Osprey: Reply to your request`` or ``Osprey: Your request was closed``.
  It names no title, text or sender.

The badge is updated every few seconds. A deployment admin sees the same
signals for a new request, titled with its kind, for example
``Osprey: Access request``.

What a Notice is
----------------

A **Notice** is a message from the deployment admins to every login: a
rebuild at 07:00, a lane closed for beam studies. It shows under **Notices**
in every list and counts once on the badge until you open it. Nobody replies
to it, declines it or closes it.

A Notice ends when an admin withdraws it, or 30 days after it was posted.
A deployment admin posts one with **New notice** at the head of the Requests
dialog.

.. seealso::

   :ref:`multi-user-requests`
      Who receives requests, how they are closed from the host, the config
      keys, the tracker and prepared limit changes.

   :doc:`send-feedback`
      Feedback where Requests are off.

   :doc:`canopy-library`
      Review a CANOPY screen a user asks to share.
