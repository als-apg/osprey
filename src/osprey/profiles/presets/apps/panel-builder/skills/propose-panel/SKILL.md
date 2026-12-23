---
name: propose-panel
description: >
  How a screen built in the Screens tab (CANOPY) gets to the shared screen
  library on this deployment: the `propose_panel` tool, which opens a request a
  maintainer reviews on the deployment's forge. Use this for ANY request to
  propose, share, publish, submit, push or hand in a screen, panel or draft
  "for the library", "for review" or "for everyone", also as the last step of
  "build a screen and propose it". Do not use `request_push` or a forge tool
  for it. Also use it to say which proposals still wait for review
  (`panel_proposals`).
---

# Proposing a screen for the library

A draft is the person's own until it is proposed. When they ask for it to be
shared, and the canopy-panel-design skill's checklist has no "no":

1. Run `check` once more and fix every error.
2. Read `panel_proposals`: a screen already waiting for review is not proposed
   a second time under another name.
3. Call `propose_panel` with the draft's id, an `area` (the library folder the
   screen goes in: a plain lower-case name such as `rf`, `vacuum-sr` or
   `ar-magnets`), a one-line `title` and a `note` that says what the screen is
   for and names every channel it can write, or "writes nothing".

The drafts the screen embeds or opens go with it, when they sit in the same
folder as the screen or below it: a row template beside the page, a detail page
in a subfolder. Keep a page and its parts together for that reason. A reference
to a screen that is neither among the drafts nor in the library is reported in
the answer as leading nowhere: fix it and propose again. The screen is also
added to the library's menu, under the area.

The person is asked before the call runs, on every login; say plainly what will
be proposed and where. The answer carries the address of the request on the
deployment's forge (a merge request or a pull request): give it to the person.
That request is the review. Nothing is in the library until a maintainer merges
it, and the draft stays in the draft store meanwhile.

A draft that is waiting for review says so in the Screens tab: its row in the
sidebar's Drafts section reads "In review", with where it goes in the library
and a link to the request. There is no separate panel or section for proposals.
Point the person there when they ask where to see their proposals; the list of
everyone's is what `panel_proposals` answers.

Where this application is on, `propose_panel` is how a screen goes to the
library from a chat. Do not use `request_push` or a forge tool for it.
