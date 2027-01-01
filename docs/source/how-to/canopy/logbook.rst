.. _canopy-logbook:

Screens in the Logbook
======================

A logbook entry can hold a screen as it was: its picture, the values it
showed and the writes sent from it. From the entry you can open the screen
again and return to its recorded setpoints.

An entry can also hold the view of a CANOPY tool: its picture, its settings and
the curves it drew. From the entry you can open the view again and compare it
with live data.

.. _canopy-log-screen:

Log a screen or a tool's view
-----------------------------

To put a screen into the logbook, open the **More** menu (**⋯**) in the
screen's header and choose **Log this screen**. The Logbook panel opens with a
new draft: the subject is the screen's title, the text names the control
target and the capture time, and a picture of the screen and its data are
attached. Complete the draft and press **Submit**. Nothing is in the logbook
before that. If your terminal has no Logbook panel, the action is not offered.

To log the view of a tool, open the tool under **Tools** in the **SCREENS**
panel's sidebar and add your channels. For a waveform, for example, open
**Waveform Plot**, type the channel into **Add Live PV** and press Enter (in the
demo, ``SR:MAG:SEPTUM:01:CURRENT:WAVEFORM``). When the curve is drawn, press
**Log this view** in the bar above the panel. If the panel is split into tiles,
the action is in the **Log** menu (the notebook) in the bar of the tool's own
tile. The draft opens as it does for a screen, with the channels in the subject.
A Data Browser view is logged with all its plots and formula curves.

To log one particular moment of a waveform or a correlation, first choose
**Pause** in the **⋯** menu in the bar above the panel.

To add a further screen or view to the same entry, leave the draft unsent, go to
that screen or view and choose **Add to open draft**, next to the log action.
The text you typed stays, but files you attached by hand are dropped, so attach
those last. An entry holds up to eight screens and views together. The draft
expires an hour after the last one was added.

For each screen the entry holds:

- the picture;
- the data: the value (for a waveform or an image, only its size), units, alarm
  severity and limits of every channel shown, not of those on hidden tab pages;
- the writes sent from the screen since it was opened, each with its outcome. A
  write you declined, or one refused before it was sent, is not listed. For a
  write to an array the entry holds the array's length and the first 16 elements
  changed, not the whole array. A write to table cells, such as a paste, counts
  every cell it writes as changed, also one whose value stayed the same. When a
  screen reloads itself, for example after you pick an entry in a macro chooser,
  the list starts anew. Reloading the screen from its menu keeps the list;
  reloading the browser page does not.

For each view the entry holds:

- the picture;
- the tool's settings, its drawings, and the statistics and fit lines it showed;
- every curve as it was drawn, with the time of its data and the reference it
  was compared with or, in a correlation, the channel it was plotted against. A
  disconnected channel is listed as such.

Only drawn points are kept, so the entry can hold fewer points of a curve than
the channel has. Under **Acquisition**, **Decimation** (in **More**) limits what
Waveform draws, by default to 4096 points of a curve, and **Max points** what
Correlation draws, by default to the latest 1000. For a period over 30 minutes
the Data Browser draws averages of the archived samples, and the entry keeps
those averages. The entry's **Signals** table gives the number of points at the
source, drawn and kept for each curve, and a notice says when points are
missing.

Data larger than 1 MiB is cut to that size, and the entry says that the record
was cut. Of a screen, what an operator can set is dropped last. Of a view, only
points are left out. A curve keeps its peaks. A correlation keeps a sample with
the smallest and largest values and the points farthest from the fit line. The
fit and the statistics stay those of all the points drawn.

The entry lists the control target, the capture time and a screen's writes or a
view's settings under its text. For a write to an array it shows the first eight
changed elements and counts the rest. A logbook search for a channel's full name
also finds the entries whose logged screens or views hold that channel.

A facility logbook that takes only text receives only the text. The Logbook
panel keeps the picture and the data.

.. _canopy-restore-from-entry:

Restore setpoints from an entry
-------------------------------

A logged screen keeps its setpoints as they were, so you can return to them
without typing each value. Open the entry in the Logbook panel. Each logged
screen in it has two buttons:

- **Reopen screen** opens the screen in the **SCREENS** panel with its recorded
  macros and tab pages. It shows the present values, not the recorded ones.
- **Restore setpoints** opens it the same way, with a bar above the screen.
  Press **Restore setpoints** in that bar to open the write dialog. Nothing is
  written before you confirm it.

The dialog lists each channel's present value beside the recorded one. For a
control that sets one bit, it shows the bit and the whole number that would be
sent now, not the recorded number. Clear the checkbox of every channel you do
not want to write. Only controls that set a value are offered, such as entry
fields and sliders, and only those on the screen as it is now. Push buttons are
left out. A recorded value that the screen cannot write now is listed as *not
restorable* with the reason, for example a value outside the control's range. So
is an array, such as an editable table: the entry keeps its size, not its
values. A setpoint without one usable recorded value, such as a channel that was
disconnected when the screen was logged, is not listed. If the record was cut,
the dialog says that setpoints may be missing.

A control with a write password asks for it before the dialog opens. Without
the password it is listed as *not restorable*.

Every write is checked like any write from a screen. The writes are sent one
after another and stop at the first one that is refused or that the machine does
not read back as sent. They also stop when the control target changes, or when a
control would now send something else than the dialog showed. Those already sent
are not undone.

If the screen was recorded on another control target, or its values were not
live, the entry says so and offers only **Reopen screen**. A screen from a
personal store, or one that is no longer in the library, has neither button. A
user without the CANOPY panel sees neither button on any entry.

.. _canopy-open-logged-view:

Open a logged view again
------------------------

Open the entry in the Logbook panel. Each logged view in it has two buttons.
Both open the view in a tab of the **SCREENS** panel, and neither writes to the
machine:

- **Show recorded** draws the curves as they were logged. Nothing in the tab is
  live, so it needs no connection to the machine. A line above the view gives
  the time of the data, in your browser's time zone; the tool repeats it in UTC.
- **Reopen live** reads the same channels again up to the present, with the
  logged settings. Only a fixed time range in the Data Browser shows the logged
  period again. A snapshot taken as reference, a frozen shot and curves that
  already came from the logbook are taken from the entry.

To compare a logged view with live data:

1. Press **Show recorded**.
2. Under **Signals**, type the channel into **Add Live PV** (in the Data Browser
   **Add PV**, in a correlation **Add Y PV**) and press Enter. It can be the
   channel of a recorded curve: the live curve is drawn beside the recorded one,
   whose name in the legend gives the time of its data, in UTC.

   In the Data Browser the curve goes to the plot in front. It is shifted in time
   so that the present lies at the end of the recorded period, and the legend
   gives the shift, for example *shifted by −7 d*. In a correlation the channel is
   plotted against the same X channel.

3. If a waveform was logged with a reference subtracted, switch **Subtract
   reference** off to see both curves as measured. While it is on, the two can
   have different references subtracted.
4. To keep the comparison, press **Log this view**. In the new entry each
   recorded curve keeps its time and control target and names the entry it came
   from.

Both buttons also work when you are on another control target than the recorded
one. The entry says so, and live curves come from the target you are on. If
CANOPY cannot open a view, the entry gives the reason in place of the buttons. A
user without the CANOPY panel sees neither button.
