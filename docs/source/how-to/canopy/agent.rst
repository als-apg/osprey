.. _canopy-agent:

The Agent in the Panel
======================

The agent reaches your CANOPY and nobody else's. Its CANOPY tools fall into
three groups:

- **Look** --- read a screen, including the one you have open, take a
  screenshot, read a channel, search channel names, check a screen for errors.
  No prompt.
- **Arrange** --- open, close, split and zoom tabs, open a collection, set
  Trace's channels (``get_workspace``, ``set_workspace``). No prompt, because
  none of it touches the machine. What changed is highlighted, each batch is a
  row in the terminal's activity log (**⋯ More**), and anything the agent
  closes comes back with the closed-tabs toast's **Undo** or **☰ → Recently
  closed**.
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
