.. _how-to-machine-state:

=============
Machine State
=============

After a shutdown some settings come back with other values, and nobody notices.
The machine-state app finds them: it compares the machine with a moment when it
worked and lists the settings that differ, by system.

A **machine state** is the values of a list of channels at one moment. Your
facility writes the list. Each side of a comparison is the machine now, a state
you saved, or a past time read from the archiver.

The app never writes to the machine, so it does not put a state back. Restore
settings with the tools your facility uses for it. The **Save** and **Restore**
buttons of a CANOPY screen are something else: they keep a few values of that
screen (:doc:`/how-to/canopy/use-screens`).

Machine states exist for the real machine only, the target the
:ref:`control-target chip <web-terminal-session-posture>` calls **Live**. On a
login that is on the simulator or the stand-in, the app says so and shows
nothing.

Switch it on
============

The app ships with OSPREY and is off by default.

1. In your deployment repository, run ``osprey app add machine-state``. It
   copies the app into ``apps/machine-state/`` and lists it in ``profile.yml``.
2. Write the list, ``facility/machine_state.yaml`` (below).
3. Run ``osprey build`` and ``osprey up``.

The **Machine state** view is then in the Channels panel of every login that
shows the app. Without a list, or without a real machine configured, the build
goes through and the view is missing. On a new ``demo`` deployment the view opens,
but says that the login is on the simulator.

The app reads the machine from a container of its own. Where the container
network does not reach your control system, give that container ``network: host``
(:doc:`build-your-own-app`).

Write the list
==============

List what somebody would have to set again: timing, RF, magnets, feedback
switches. A few hundred channels are fine. A setting that is no channel, such as
a knob on a front panel or a cable, cannot be listed.

``facility/machine_state.yaml`` holds one entry per channel. This one uses
channels of the example facility:

.. code-block:: yaml

   # facility/machine_state.yaml
   - channel: GTL:GUN:EGUN:01:PHASE:SP
     system: Injector
     limit: {absolute: 0.1}
   - channel: BR:MAG:KICKER:01:VOLTAGE:SP
     system: Injection
     limit: {absolute: 0.05}
   - channel: SR:RF:CAVITY:01:FREQUENCY:SP
     system: Storage ring RF
     limit: {absolute: 1.0e-5}
   - channel: SR:MAG:QF:01:CURRENT:SP
     system: Storage ring magnets
     limit: {relative: 0.001}
   - channel: SR:VAC:VALVE:01:OPEN:SP
     system: Vacuum
     kind: switch
   - channel: SR:DIAG:DCCT:01:CURRENT:RB
     system: Beam
     kind: reading
     limit: {absolute: 1.0}

``channel``
   A channel of the facility description that holds one value, not an array. Its
   unit and label come from there.

``system``
   The heading the channel is shown under, in the words your operators use.
   Optional. Systems appear in the order of the list.

``kind``
   ``setting`` (the default) is a value somebody sets. ``switch`` is a setting
   that selects a state, such as on or off. ``reading`` is a value the machine
   reports. Readings change with beam, so they are counted apart from the
   settings that differ.

``limit``
   The largest change that still counts as the same: ``absolute`` in the
   channel's unit, or ``relative`` as a fraction of the larger value. Only a
   float or int channel takes one. Without a limit any change counts, except the
   rounding of a number the archiver keeps in single precision.

An unknown channel, a channel listed twice or a wrong entry stops the build, and
the message names the channel.

Tune the list
-------------

Some settings change all the time, because a feedback or a program writes them.
Find them before you rely on the list:

1. Compare two past times of the same run, for example an hour apart, between
   which nobody changed the machine. Without :ref:`past times
   <machine-state-past-times>`, save two states an hour apart and compare those.
2. Look at each channel under *different*. Give it a ``limit`` above its normal
   movement, make it a ``reading``, or take it out. Then run
   ``osprey build`` and ``osprey up`` again.
3. Repeat with two other moments until few channels are left.

Save a state
============

Press **Save state now…**, give a name and, if you like, a comment. The app
reads the whole list and says how many channels gave no value. The values of a
saved state cannot be changed afterwards.

To save a past moment, compare that time first (next section). The button then
reads **Save state…** and offers that time beside now.

Mark the state everybody should compare with as the **reference**, in the save
dialog or under the ⋯ button of a saved state. There is one reference for all
logins.

Saved states are shared: every login that shows the app sees them, with the
person who saved each. **Delete…** under the ⋯ button removes a state for
everybody, for good. On a login whose tier is ``never`` the view compares and
cannot save, mark or delete (:doc:`/how-to/web-terminal/multi-user/tiers`).

The states are files in ``var/state/machine-state/machine-state/`` of the
deployment. A build, a restart and ``osprey reset`` leave them there.

Compare
=======

.. figure:: /_static/screenshots/machine_state_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The Machine state view: the saved states, the reference compared with now, the number of channels in each group, and the settings that differ by system

.. figure:: /_static/screenshots/machine_state_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The Machine state view: the saved states, the reference compared with now, the number of channels in each group, and the settings that differ by system

The Machine state view on channels of the example facility, with made-up
values. Captured with OSPREY |captured_machine_state|.

The view opens with the reference on the left, or the newest state when none is
marked, and the machine now on the right. Press a side to choose now, a saved
state or a past time. The values shown are those of the last read: press **Read
again** for new ones.

Every channel is in exactly one group. Press a group to see its channels:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Group
     - Meaning
   * - different
     - Settings and switches that changed by more than the list allows.
   * - readings differ
     - The same for readings.
   * - no answer, not archived, no value then, archive unclear
     - The control system or the archiver gave no value for at least one side.
   * - not comparable
     - A value is invalid, an array or not a number, or the two differ in type or
       unit.
   * - not in both lists
     - The channel was added to the list, or taken out, after a state was saved.
   * - same
     - Compared, and not different.

Select a channel for the reason it was not compared, the time each value was
sampled, its alarm and, where the deployment has a put log, who wrote it last.

**No difference does not mean that the machine is the same.** It means that the
channels that were compared agree. Look at the groups that were not compared as
well, and remember what the list does not hold.

After a shutdown
----------------

Before the shutdown, save a state during good operation and mark it as the
reference. If nobody did, pick that time from the archiver and save it.

Compare when a system is back on, not while it is being switched on. Equipment
that is off shows up as many settings at zero, and the heading of each system
counts them. Go through one system at a time: type its name into the search
box, or ask the agent to compare that system alone. Compare the whole list once
beam is back.

.. _machine-state-past-times:

Past times
==========

Past times are read from the EPICS Archiver Appliance that the deployment's
``archiver`` section names (:doc:`/how-to/control-systems/use-connectors`). The
app takes the last value from the year before the time you ask for. With another
archiver, or with none, the view says that past times are not available. Saving,
and comparing saved states with now, work without one.

If the ``archiver`` section names an ``auth`` variable or a ``tls.ca_bundle``,
give both to the app's container too, under the same name and the same path:

.. code-block:: yaml

   # profile.yml
   apps:
     machine-state:
       services:
         machine-state:
           env: [OSPREY_ARCHIVER_TOKEN]
           mounts:
             - source: /etc/ssl/certs/site-ca.pem
               target: /etc/ssl/certs/site-ca.pem

From the agent
==============

Ask in your own words: *what is different from the reference*, *which RF
settings changed since Monday morning*, *save the machine state as "before RF
work"*. The agent reads the same states and the same comparison as the view, and
gives a link that opens the comparison there.

Saving a state and marking the reference ask you to confirm every time, also on
a login whose tier is ``never``. The agent cannot delete a state or remove the
reference mark.
