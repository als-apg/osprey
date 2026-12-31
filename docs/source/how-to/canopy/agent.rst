.. _canopy-agent:

The Agent in the Panel
======================

The agent reaches your CANOPY and nobody else's. Its CANOPY tools fall into
three groups:

- **Look** --- read a screen, including the one you have open, read the tool
  view you have open, take a screenshot, read a channel, search channel names,
  check a screen for errors. No prompt.
- **Arrange** --- open, close, split and zoom tabs, open a collection, set
  the Data Browser's channels, open a logged view again (``get_workspace``,
  ``set_workspace``). No prompt, because none of it touches the machine. What
  changed is highlighted, each batch is a row in the terminal's activity log
  (**☰ More**), and anything the agent closes comes back with the closed-tabs
  toast's **Undo** or **☰ → Recently closed**.
- **Author** --- create, edit or delete a screen in your personal store,
  convert a legacy panel (``.bob``, ``.opi``, ``.edl``, ``.ui``), or ask for a
  screen to join the library (``request_push``). The first edit to your
  drafts asks you, and the card offers **Allow draft edits for this session**:
  one answer for the creating, editing and converting that building a screen
  takes, until the chat session ends. Deleting a draft and asking for a
  library review ask on every call. A deployment sets
  ``approval.tools.<tool>: always`` to have a draft tool ask every time, or
  ``skip`` to have it never ask.

Ask about the screen in front of you ("what is off on this screen?") and the
agent reads the screen on view in your active CANOPY window, without asking
you first. It gets what the screen shows as data, not only as a picture: the
widgets, each channel with its value (for a waveform or an image, only its
size), units, alarm severity and limits, the open tab pages, and the writes
sent from the screen since it was opened or last reloaded itself. Each such
read is a row in the activity log, naming the screen, or saying why there was
none to read, such as no CANOPY window open. Look there to see which screen the
agent read and when.

A screenshot carries this data beside the image, but not your writes: like a
read of a screen by name, it renders the screen afresh, away from your
window. Neither adds a row.

The agent reads an open view of the Waveform or Data Browser tool as it reads
the screen on view. It gets the settings, the curves as drawn and the
statistics, and it is told which curves come from the logbook. It cannot read or
log the view of another tool, and a screenshot cannot show a tool.

Ask the agent to log what you have open ("put this waveform in the logbook"),
and it writes a logbook draft with the picture and the data of your own tab, or
adds them to the draft you have open. It asks you before it does either, and the
draft is yours to complete and submit (:ref:`canopy-log-screen`).

The agent can also work with a logged view: read its curves from the entry, open
it in your window live or as recorded, add a live curve beside the recorded one
and switch the subtraction of the reference on or off
(:ref:`canopy-open-logged-view`). None of this takes a prompt, and the activity
log names the entry whose view was opened.

The agent never writes a channel through CANOPY: its writes stay on OSPREY's
own write tools and their approval. Your own actions win: if you change the
panel while an agent command is on its way, the command fails and the agent
looks again. While a write dialog is open, the agent's arranging waits for it
to close.

.. note::

   In this release the CANOPY payload carries no screen-format specification.
   When the agent checks a screen, the result carries one warning,
   ``spec_unavailable``: the schema checks did not run, everything else did.
   Read such a check as incomplete, not as a pass.

.. seealso::

   :doc:`/how-to/apps/build-a-screen-by-chat`
      Build a screen with the agent, from the first request to the library.
