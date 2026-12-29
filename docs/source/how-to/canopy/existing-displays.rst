.. _canopy-existing-displays:

Bring in Existing Displays
==========================

A facility that runs EDM or Phoebus already has its displays. CANOPY does not
ask you to draw them again: a converter reads the display file and writes a
CANOPY screen with the same widgets, channels and macros. The converted
screen is a screen like any other. It shows live values, writes through the
same checks, and can be logged, edited and shared.

What can be converted
---------------------

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - Display tool
     - File
     - Notes
   * - Phoebus Display Builder
     - ``.bob``
     - A Phoebus ``color.def`` can be passed along, so named colors keep
       their meaning.
   * - CS-Studio BOY
     - ``.opi``
     - Read by the same converter front end as ``.bob``.
   * - EDM
     - ``.edl``
     -
   * - caQtDM
     - ``.ui``
     - Told apart from a PyDM file by the caQtDM widgets in it.
   * - PyDM (Qt Designer)
     - ``.ui``
     -

The list grows with the converter, **PyDMConverter**, which comes with the
CANOPY payload.

The ``demo`` preset has two converted displays, one from Phoebus and one from
caQtDM. Both open from the *Demo* collection in the **Screens** panel.

.. figure:: /_static/screenshots/demo_display_phoebus_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The storage ring RF display on a CANOPY screen: the beam current and lifetime above two boxes, one per cavity, with voltage, tuner, power and temperature values and the status lamps.

   Storage ring RF, converted from Phoebus. Captured with OSPREY
   |captured_demo_displays|.

.. figure:: /_static/screenshots/demo_display_phoebus_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The storage ring RF display on a CANOPY screen: the beam current and lifetime above two boxes, one per cavity, with voltage, tuner, power and temperature values and the status lamps.

   Storage ring RF, converted from Phoebus. Captured with OSPREY
   |captured_demo_displays|.

.. figure:: /_static/screenshots/demo_display_caqtdm_light.png
   :class: only-light
   :figclass: only-light
   :width: 100%
   :alt: The storage ring vacuum display on a CANOPY screen: a row per sector with its pressure and lamps, sector 3 marked CHECK, a chart of the beam current and the sector 3 pressure, and the controls of gate valve 3.

   Storage ring vacuum, converted from caQtDM. Captured with OSPREY
   |captured_demo_displays|.

.. figure:: /_static/screenshots/demo_display_caqtdm_dark.png
   :class: only-dark
   :figclass: only-dark
   :width: 100%
   :alt: The storage ring vacuum display on a CANOPY screen: a row per sector with its pressure and lamps, sector 3 marked CHECK, a chart of the beam current and the sector 3 pressure, and the controls of gate valve 3.

   Storage ring vacuum, converted from caQtDM. Captured with OSPREY
   |captured_demo_displays|.

Not everything a display tool can do has a counterpart on a CANOPY screen. A
widget or a rule the converter cannot express stays on the screen with a
warning on its node, and a script the converter cannot translate is kept as a
comment and does not run. Shell commands do not run either.
Read the warnings before you rely on a converted screen.

Convert one display with the agent
----------------------------------

Give the agent the file and ask ("convert ``rf-overview.bob`` into a
screen"). The agent converts the display together with the displays it links
to, copies the images beside it, and the result lands in your personal store,
where only you see it. It asks before it writes the drafts (:doc:`agent`). Open the
screen, compare it with the original, and have the agent fix what the warnings
name. To give the screen to everyone, ask for it to join the library
(:doc:`share-screens`).

Convert a whole tree for the library
------------------------------------

To bring in many displays at once, convert the directory that holds them
straight into the deployment's library, and commit the result. The ``demo``
preset does this for one Phoebus and one caQtDM display: their sources are in
``web/canopy/sources``, beside the library.

.. code-block:: bash

   python -m pydmconverter web/canopy/sources web/canopy/library/screens bob --target react --override
   python -m pydmconverter web/canopy/sources web/canopy/library/screens ui --target react --override

The third argument limits a run to one file type. Run the commands from an
environment that has the PyDMConverter wheel of your build
(:ref:`canopy-library-dev-server` shows how to make one), then regenerate the
library's report and commit both together (:ref:`canopy-library-report`).
After the display files change, convert again.

Displays that a tool on the host generates, and that are too many or change
too often to commit, are served beside the library as a
:ref:`screen set <canopy-library-screen-sets>`.

.. seealso::

   :doc:`share-screens`
      The library, its report, and how a screen is reviewed.

   :doc:`author-screens`
      What to add to a converted screen by hand, such as the wording of a
      write dialog.
