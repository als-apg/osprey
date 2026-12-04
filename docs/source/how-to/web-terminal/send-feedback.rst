.. _how-to-send-feedback:

Send and Retrieve Feedback
==========================

Anyone using the Web Terminal can report a problem, or ask for something, from
the terminal itself — no bug tracker account, no separate form. The **Feedback**
control sits in the footer of the sidebar, next to the **Docs** link, and
opens a dialog with a text box, a channel picker, and two attachment
checkboxes. Where Requests are on, **New request → Problem** replaces it (see
below).

Every submission is recorded on the deployment it was sent from, whichever
channel the sender picks. Facility staff read those records back with
``osprey feedback list`` and ``osprey feedback export`` — see
:ref:`feedback-retrieval` below.

Who reads a submission
----------------------

In a terminal behind a login, with Requests on (:ref:`multi-user-requests`),
the sidebar shows **Requests** and no **Feedback** row. Report a problem with
**Requests → New request → Problem** (:doc:`requests`):

- Its **Session context** switch attaches what the session-context checkbox
  below attaches.
- Deployment metadata always goes with it.
- It is the same single record entry a Local send writes, and
  ``osprey feedback list`` lists it.
- The people who run the deployment, the receivers, read its text and the
  attached session context in their **Requests** dialog. The form says so
  before you send.
- It is never copied to a tracker.

Without Requests (a terminal with no signed-in person, or
``requests.enabled`` off), the **Feedback** row and dialog described below
are shown. Either way, facility staff read every submission back with the
commands below.

Choose a channel
----------------

Pick **Local** when the report is for this deployment's operators (the usual
case in a control room). It keeps the report on this deployment, and it is the
only channel that works with outbound access blocked.

**Local** and **Email** are always offered. Between them sits one channel per
issue tracker the facility configured (a GitHub repository or a GitLab
project), captioned however the facility named it. Switching between channels
keeps the typed text and both checkboxes as they were.

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - Channel
     - What it does
     - Use it when
   * - **Local**
     - Writes the report to this deployment and nothing else. **Send** is the
       only button.
     - The report is for the people who run this deployment — the usual case in
       a control room, and the only one that works with outbound access
       blocked.
   * - **An issue tracker** (GitHub or GitLab)
     - Also opens a new-issue tab on that tracker. Without session context the
       issue body arrives complete. With it, the whole report (text, metadata,
       session context) is copied to the clipboard, and the issue body is a
       single line saying to paste it there: the context is far too large to
       prefill.
     - The report belongs with the people who read that tracker, and the
       sender has an account there.
   * - **Email**
     - Also opens a mail draft to the configured address, following the same
       rule: complete when it fits, one paste when session context (or a very
       long report) is attached.
     - There is a maintainer address to write to and no issue tracker in the
       loop.

The tracker and Email channels never send anything by themselves. OSPREY
prefills a tab or a draft in the sender's own browser and mail client; the
sender still reviews it and presses send. The server posts nothing off the
host, on any channel.

Both outbound channels write the same record on the deployment as a Local send
does, so the facility keeps its own copy of every report even when the
conversation continues in a public issue.

A tracker the deployment has not configured is not offered at all. If the
Email channel has no address behind it, its radio button still appears, but the
action is refused with a short explanation rather than aiming the report
somewhere nobody reads. See :ref:`feedback-configuration`.

What gets attached
------------------

The dialog's ``(?)`` control opens a plain-language disclosure of exactly what
leaves the page — the same list as this section.

**Always sent**, with no checkbox to turn it off:

- the feedback text that was typed,
- a timestamp,
- the sender's username, when the deployment knows it (in a single-user or
  development setup this falls back to the account the server runs under).

**Deployment metadata** — the checkbox is **on** by default. It adds:

- the OSPREY version,
- the preset the deployment was built from, with a short prefix of its hash,
- the channel-finder mode,
- the application name,
- the sender's browser,
- an *escalate to OSPREY* link, when the deployment has one configured: a
  prefilled upstream issue that carries the deployment's identity and none of
  the report's text, for a maintainer who forwards a framework bug.

Turning it off does not remove the text, the timestamp, or the username, which
travel either way.

**Session context** — the checkbox is **off** by default, and is greyed out with
"no session yet" when there is no live session to attach. It adds:

- the session's id — on the tracker and Email channels the issue title or
  mail subject also carries a short prefix of it, so the message can be matched
  to the deployment's own record even if the paste step is missed,
- the session's tool-call and agent event log,
- its chat history,
- the terminal scrollback,
- an artifact inventory listing **titles and ids only**, in two sections: the
  artifacts this session owns (its row in the gallery sidebar), and artifacts
  no session owns from the same time window.

The second section is not this session's work: it may come from the chat panel
or a CLI conversation. Only titles and ids appear — never contents — but a
sender attaching context to a **public** issue should know it is there.

Session context has a size budget. When a session is over it, the oldest
content within each part is dropped first, so a long session is attached in
part, with its most recent activity kept. The outbound copy (the clipboard payload behind a GitHub issue
or a mail draft) is trimmed harder than the record kept on the deployment,
which holds a much larger version.
Where the session had no readable transcript, the dialog says so and the
outbound copy carries the text, the metadata and a one-line note instead of a
silently empty context.

Copy session context
--------------------

A small **Copy** button on the session-context row puts the same trimmed
context on the clipboard without sending anything and without writing a
record. It is enabled whenever a session exists — the checkbox does not need
to be ticked. Reach for it when the clipboard has been overwritten after a
send, or when only the context itself is wanted — for a chat message, say,
rather than a report.

.. _feedback-retrieval:

Read the feedback a deployment collected
----------------------------------------

Every submission is one ``feedback`` entry in the deployment's agent record,
beside the session it was sent from. Two verbs read it back, both run from the
deployment repository (or with ``--repo DIRECTORY`` naming another one):

.. code-block:: bash

   osprey feedback list                        # one line per submission, newest first
   osprey feedback export --output feedback.json
   osprey feedback export > feedback.json      # same document, redirected

``list`` prints one row per submission: the record id, who sent it, when (UTC),
which channel it went out on, and the start of the message. A deployment
nobody has written to yet prints one sentence rather than an empty table.

``export`` writes each whole entry — who sent it, when, from which session and
which version of the application, how it went out, where it was truncated —
with the session steps it references resolved alongside it, as one JSON array
with one object per submission. With ``--output``, the file holds the export
and everything else stays on the terminal. Without it, stdout carries the JSON
document and nothing else, and errors and the closing summary go to standard
error.

Both verbs read with the deployment's operator login, which sees every user's
entries, so one command covers the whole deployment. They wait for pending
submissions to reach the record first, so a report sent a moment ago is in the
answer. When the record answers before every pending submission is in, the
command says so; run it again for the rest.

The record does not have to be running. With the stack up, or another host
command holding the record, the command reads that one. With nothing running,
it starts the agent record on this machine for the read and stops it again
afterwards.

Exit status is ``0`` when the read succeeded, including a deployment that has
collected no feedback. It is non-zero when the repository has no build, when
the agent record cannot be reached or started, and when an export stopped
part-way.

Point the channels at your facility
-----------------------------------

``web.feedback.trackers`` lists the issue trackers the dialog offers — a
self-hosted GitLab, the upstream GitHub repository, both — and
``web.feedback.email`` names the address behind the Email channel. The table,
the shipped defaults, and what a blank value means are in :ref:`config-web`;
the tracker list itself is described in :ref:`feedback-trackers`. The Local
channel is always available and needs no configuration at all.

.. note::

   The feedback dialog is behind the terminal's own gate: only a browser
   holding a session can open it, the same as for any other terminal action. It
   draws no line *within* a session, though — anyone sitting at a signed-in
   terminal can send a report — so read a stored report as coming from that
   terminal, not from a named person.

.. seealso::

   :doc:`operate`
      Running the terminal the feedback dialog lives in.

   :ref:`config-web`
      The full ``web`` settings table.

   :doc:`multi-user/requests`
      How receivers read and answer the Problem requests Feedback files.

   :doc:`/reference/cli`
      ``osprey feedback list`` and ``osprey feedback export`` with every option.
