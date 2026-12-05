.. _how-to-requests:

File and Follow Requests
========================

A **request** asks the people who run the deployment for something only they
can change: write access, a channel in the limits, a Python package, a panel
shipped to every login, a fix for something broken. They are the deployment
admins. They read each request in their own terminal and answer it there.

Requests exist in a terminal behind a login. A terminal with no signed-in
person shows no **Requests** row and offers no request anywhere. The people
who run the deployment set Requests up in :ref:`multi-user-requests`.

The Requests row
----------------

The **Requests** row sits in the footer of the sidebar. Its badge counts what
is new for you. **Requests** opens a dialog with a list on the left and the
selected request on the right.

Your list holds the requests you filed, under **Waiting** and **Answered**,
and every open Notice under **Notices**. A deployment admin's list holds every
request in the deployment. Each row shows the kind, the title, its age and
its state, and a mark while it has something you have not opened. Opening the
request clears the mark.

Where a request is filed from
-----------------------------

Every route opens the same form in the Requests dialog. The form shows the
kind, a title, a text, and a list headed **Sent with the request**.

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Where
     - Kind
     - What is filled in
   * - **New request** at the head of the Requests dialog
     - You pick
     - Nothing. Pick one of **Publish**, **Access**, **Machine data**,
       **Environment** or **Problem**; each has a one-line hint.
       **Problem** adds a **Session context** switch.
   * - **Request access** on a tool call the terminal refused
     - Access
     - The refused call. Offered when your tier does not allow the call.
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
       confirm before it files, every time.

A refusal for any other reason offers no request: a write you were asked to
approve, a call that can be retried, a scheduled run.

Where Requests are on, the sidebar has no **Feedback** row. **New request →
Problem** takes its place (:doc:`send-feedback`).

If the same request is already waiting, the form says
``This request is already waiting. Nothing new was sent.`` and files nothing.

What is sent
------------

The request carries its kind, its title, its text and the items listed under
**Sent with the request**. The terminal adds your login; you do not type it.
Nothing else from your session goes with it. A **Report this answer** request
carries ``This answer's text and its tool call. Nothing else from the
conversation is sent.``

A **Problem** is the exception. It is sent as a Feedback submission, so it
also carries the OSPREY version, the preset, the app and your browser. With
**Session context** on, it carries the session's event log, chat history and
terminal scrollback (:doc:`send-feedback`). The switch is off by default and
greyed out while there is no session. The form says ``The people who run this
deployment read this text and the session context you attach.``

In a terminal, only you and the deployment admins read your requests. The
deployment may also copy each request to a private
tracker; the form names the tracker before you send, and the request shows the
item's link once it is posted. A Problem filed from the form is never
copied.

What the states mean
--------------------

.. raw:: html

   <div class="osprey-diagram">
   <svg viewBox="0 0 960 236" role="img" aria-labelledby="requests-states-title requests-states-desc">
     <title id="requests-states-title">The states of a request</title>
     <desc id="requests-states-desc">A filed request is waiting. A deployment admin accepts or declines it; the sender can withdraw it while it waits. An accepted request is marked live once the change is in place. Declined, withdrawn and live close the request.</desc>
     <defs>
       <marker id="requests-states-arr" viewBox="0 0 8 6" refX="7" refY="3" markerWidth="8" markerHeight="6" orient="auto-start-reverse">
         <polygon points="0,0 8,3 0,6" fill="context-stroke"/>
       </marker>
     </defs>
     <text class="te" x="40" y="24">OPEN</text>
     <text class="te" x="760" y="24">CLOSED</text>
     <line class="e" x1="200" y1="118" x2="320" y2="118" marker-end="url(#requests-states-arr)"/>
     <line class="e" x1="480" y1="118" x2="760" y2="118" marker-end="url(#requests-states-arr)"/>
     <path class="e" d="M120,90 L120,62 L760,62" fill="none" marker-end="url(#requests-states-arr)"/>
     <path class="e e-dash" d="M120,146 L120,190 L760,190" fill="none" marker-end="url(#requests-states-arr)"/>
     <rect class="mask" x="214" y="98" width="92" height="12" rx="2"/>
     <text class="ta" x="260" y="107" text-anchor="middle">admin accepts</text>
     <rect class="mask" x="560" y="98" width="120" height="12" rx="2"/>
     <text class="ta" x="620" y="107" text-anchor="middle">marked live</text>
     <rect class="mask" x="400" y="42" width="160" height="12" rx="2"/>
     <text class="ta" x="480" y="51" text-anchor="middle">admin declines, with a reason</text>
     <rect class="mask" x="400" y="170" width="160" height="12" rx="2"/>
     <text class="ta" x="480" y="179" text-anchor="middle">you withdraw it</text>

     <rect class="mask" x="40" y="90" width="160" height="56" rx="6"/>
     <rect class="nb-foc" x="40" y="90" width="160" height="56" rx="6"/>
     <text class="tn" x="120" y="114" text-anchor="middle">waiting</text>
     <text class="ts" x="120" y="130" text-anchor="middle">filed, not answered</text>
     <rect class="mask" x="320" y="90" width="160" height="56" rx="6"/>
     <rect class="nb" x="320" y="90" width="160" height="56" rx="6"/>
     <text class="tn" x="400" y="114" text-anchor="middle">accepted</text>
     <text class="ts" x="400" y="130" text-anchor="middle">will be done</text>
     <rect class="mask" x="760" y="34" width="160" height="56" rx="6"/>
     <rect class="nb-st" x="760" y="34" width="160" height="56" rx="6"/>
     <text class="tn" x="840" y="58" text-anchor="middle">declined</text>
     <text class="ts" x="840" y="74" text-anchor="middle">reason in the thread</text>
     <rect class="mask" x="760" y="90" width="160" height="56" rx="6"/>
     <rect class="nb-st" x="760" y="98" width="160" height="40" rx="6"/>
     <text class="tn" x="840" y="122" text-anchor="middle">live</text>
     <rect class="mask" x="760" y="162" width="160" height="56" rx="6"/>
     <rect class="nb-st" x="760" y="162" width="160" height="56" rx="6"/>
     <text class="tn" x="840" y="186" text-anchor="middle">withdrawn</text>
     <text class="ts" x="840" y="202" text-anchor="middle">taken back by you</text>
   </svg>
   </div>

.. list-table::
   :header-rows: 1
   :widths: 16 84

   * - State
     - Meaning
   * - ``waiting``
     - Filed and not answered yet. **Withdraw** takes it back.
   * - ``accepted``
     - Answered yes. Accepting changes nothing by itself; see the table
       below.
   * - ``live``
     - Done. See the table below.
   * - ``declined``
     - Not done. A decline always carries a reason, shown in the thread.
   * - ``withdrawn``
     - You took it back before it was answered.

The first answer stands. An admin who answers a request someone else already
answered is told who answered first, for example
``Already answered: carol accepted it first.`` A request answered from the deploy host shows that it was
given on the host.

Either side can reply at any time; the reply joins the request's thread.

What Accept and live mean for your request:

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Kind
     - ``accepted``
     - ``live``
   * - Publish, Access, Environment, Machine data
     - It will be done. An admin edits the deployment and rebuilds it.
     - It is in place and works now. A Machine data value outside the limits
       goes live when the deployment starts with limits that admit it.
   * - Problem
     - The problem is confirmed and being worked on.
     - The problem is fixed.
   * - Agent
     - The answer is confirmed wrong and being looked at.
     - The cause is fixed.

The admins' side of each answer is in :ref:`multi-user-requests-answers`.

.. figure:: /_static/screenshots/requests_answered_light.png
   :class: only-light
   :figclass: only-light
   :alt: alice's declined Access request as she sees it: the DECLINED
         chip, her text, "carol declined" and carol's reason in the thread,
         and a reply field
   :width: 100%

   alice's view of her declined Access request.
   Captured with OSPREY |captured_requests_answered|.

.. figure:: /_static/screenshots/requests_answered_dark.png
   :class: only-dark
   :figclass: only-dark
   :alt: alice's declined Access request as she sees it: the DECLINED
         chip, her text, "carol declined" and carol's reason in the thread,
         and a reply field
   :width: 100%

   alice's view of her declined Access request.
   Captured with OSPREY |captured_requests_answered|.

A prepared limit change
-----------------------

A deployment can prepare the limit change a Machine data request asks for: a
pull or merge request on the repository that holds the limits, moving the one
bound that excludes your value (:ref:`multi-user-requests-changes`). The
request then has a **Limit change** section with the edit, for example
``max_value of SR:MAG:HCM:02:CURRENT:SP: 12 → 14``, and the next step.
Its row in the list reads ``change prepared`` while it waits.

- **As the sender** you read ``A change is prepared for the admins to
  review.`` and a link to it, and ``Waiting for an answer. Withdraw takes it
  back and closes the prepared change.``
- **As a deployment admin** the request offers **Open**, **Reply** and
  **Decline**, and reads ``Merge it, then run osprey build and osprey up -d
  on the host. The start marks this request live.`` There is no **Accept** and
  no **Mark live**. **Decline** closes
  the change with your reason.

When no change can be prepared, the section says why, for example
``No change prepared: the record for SR:VAC:ION-PUMP:01:VOLTAGE:SP marks it
not writable``, and the request is answered like any other. When an
attempt failed, it reads ``No change prepared yet:`` with the reason and
``Retried every minute.``

How the answer arrives
----------------------

An answer or a reply to one of your requests:

- adds one to the badge on the **Requests** row,
- adds one to the count in the browser tab's title,
- marks the request's row until you open it,
- with **Desktop notifications** ticked in the Agent pane's ⋯ menu, sends a
  desktop notification while the page is hidden:
  ``Osprey: Answer to your request``. It names no title, text or sender.

The badge is updated every few seconds. A deployment admin sees the same
signals for a new waiting request, titled with its kind, for example
``Osprey: Access request``.

What a Notice is
----------------

A **Notice** is a message from the deployment admins to every login: a
rebuild at 07:00, a lane closed for beam studies. It shows under **Notices**
in every list and counts once on the badge until you open it. It has no state
while it is posted, and nobody answers it.

A Notice closes when an admin withdraws it, or 30 days after it was posted.
A deployment admin posts one with **New notice** at the head of the Requests
dialog.

.. seealso::

   :ref:`multi-user-requests`
      Who receives requests, how they are answered from the host, the config
      keys and prepared limit changes.

   :doc:`send-feedback`
      What a Problem's session context holds, and Feedback where Requests
      are off.

   :doc:`canopy-library`
      Review a CANOPY screen a user asks to share.
