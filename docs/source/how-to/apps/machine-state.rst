.. _how-to-machine-state:

=============
Machine State
=============

The machine-state app answers what is different from a moment when the machine
worked. A **machine state** is the values of a list of channels at one moment.
Your facility writes the list. You can save a state now, keep it, and compare
any two moments: the machine now, a saved state, or a past time read from the
archiver.

After a shutdown some settings come back with other values and nobody notices.
Compare the machine with a state from before the shutdown, and the settings
that differ are listed by system.

The app reads channels and writes none. A state is never written back to the
machine. It is also not the **Save** and **Restore** of a CANOPY screen: those
two buttons keep a few values of one screen so that **Restore** can write them
again (:doc:`/how-to/canopy/use-screens`). Restore settings with the tools your
facility uses for it.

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

The **Machine state** view is then in the Channels panel. It needs all three:
the app on that login, a list with at least one channel, and a configured real
machine. Without one of them the build goes through and the view is missing. The
``demo`` preset reaches no real machine: there the view opens, says that the
login is on the simulator, and shows no states.

Write the list
==============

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
   A channel of the facility description. Its unit and label come from there.
   The channel must hold one value: an array is refused.

``system``
   The heading the channel is shown under, in the words your operators use.
   Systems appear in the order of the list. It is optional: a channel without
   one is shown under **No system**.

``kind``
   ``setting`` (the default) is a value somebody sets. ``switch`` is a setting
   that selects a state, such as on or off. ``reading`` is a value the machine
   reports. Readings change with beam, so they are counted apart from the
   settings that differ.

``limit``
   The largest change that still counts as the same: ``absolute`` in the
   channel's unit, or ``relative`` as a fraction of the larger value. Only a
   float or int channel takes one. Without a limit, numbers are the same when
   they agree to single-precision rounding, and switches and texts when they
   are identical. Write small numbers with a decimal point, ``1.0e-5``: YAML
   reads ``1e-5`` as text, and the build refuses it.

A list with an unknown channel, a channel listed twice or a wrong entry stops
the build, and the message names the channel.

List what somebody would have to set again: timing, RF, magnets, feedback
switches. A few hundred channels are fine. **What is not in the list is not
compared**, and a setting that is no channel, such as a knob on a front panel or
a cable, cannot be listed at all.

Tune the list
-------------

Some settings change all the time, because a feedback or a program writes them.
Find them before you rely on the list:

1. Compare two past times of the same run, for example an hour apart, between
   which nobody changed the machine. Without :ref:`past times
   <machine-state-past-times>`, save two states an hour apart and compare those.
2. Look at each channel under *different*. Give it a ``limit`` above its normal
   movement, make it a ``reading``, or take it out.
3. Repeat with two other moments until the group is short.

Save a state
============

Press **Save state now…**, give a name and, if you like, a comment. The app
reads the whole list and says how many channels gave no value. The values of a
saved state cannot be changed afterwards.

To save a past moment, compare that time first (next section). The button then
reads **Save state…** and offers that time beside now.

Mark the state everybody should compare with as the **reference**, in the save
dialog or under the … button of a saved state. There is one reference for
all logins.

Every login of the deployment sees the same states, with the person who saved
each. **Delete…** under the … button removes a state for all of them. The
reference has to lose its mark first. A deleted state cannot be brought back.

The states are files in ``var/state/machine-state/machine-state/`` of the
deployment. A build, a restart and ``osprey reset`` leave them there.

A login whose tier is ``never`` can compare, but its view cannot save, mark or
delete (:doc:`/how-to/web-terminal/multi-user/tiers`).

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
marked, and the machine now on the right.
Press a side to choose now, a saved state or a past time. Press a state in the
sidebar to compare it. **Read again** reads both sides once more.

Every channel is in exactly one group:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Group
     - Meaning
   * - different
     - Settings and switches that changed by more than their limit, or at all
       when they have none.
   * - readings differ
     - The same for readings.
   * - no answer
     - The channel did not answer when it was read. Its server may be off.
   * - not archived
     - The archiver does not hold the channel.
   * - no value then
     - The archiver holds the channel but gave no value from the year before
       that time.
   * - archive unclear
     - The archiver gave no value and did not say whether it holds the channel.
   * - not comparable
     - The control system calls a value invalid, a value is an array or not a
       number, one side is text and the other a number, or the units differ.
   * - not in both lists
     - The channel was added to the list, or taken out, after one of the states
       was saved.
   * - same
     - Compared, and not different.

Press a group to see its channels. Select a channel for the time each value was
sampled, its alarm and, where the deployment has a put log, who wrote it last.
With a :ref:`channel directory <channel-finder-directory>` the channel opens its
own page.

**No difference does not mean that the machine is the same.** It means that the
compared channels of the list agree. Look at the groups without a value as well.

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
``archiver`` section names
(:doc:`/how-to/control-systems/use-connectors`). With another archiver, or with
none, the view says that past times are not available. Saving, and comparing
saved states with now, work without one.

The app reads the archiver from a container of its own. If your archiver asks
for a login or uses a certificate the image does not trust, name the variable
and mount the file for that container too:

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

``env`` takes the name the archiver's ``auth.token_env`` or
``auth.password_env`` states, and ``target`` is the path its ``tls.ca_bundle``
states. The app reads both when it starts, so restart it after a change.
:doc:`build-your-own-app` describes the block, and its ``network: host`` for a
control system the container network does not reach.

From the agent
==============

Ask in your own words: *what is different from the reference*, *which RF
settings changed since Monday morning*, *save the machine state as "before RF
work"*. The agent answers from the same states and the same comparison, and
gives a link that opens the comparison in the view.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Tool
     - Does
   * - ``machine_state_status``
     - Says whether this login can use machine states, whether past times can
       be read, and which state is the reference.
   * - ``machine_state_list``
     - The saved states, newest first.
   * - ``machine_state_open``
     - The values of one saved state.
   * - ``machine_state_compare``
     - Compares two moments, over the whole list or some systems.
   * - ``machine_state_save``
     - Saves a state, now or from a past time.
   * - ``machine_state_mark``
     - Marks a saved state as the reference.

The last two ask you to confirm every call, on every tier. The agent cannot
delete a state or remove the reference mark.
