=========
Optimizer
=========

The optimizer tunes machine setpoints to make one measured value lower or
higher. You tell the OSPREY agent in the chat what to tune. The agent drafts
the run. You review the draft, start the run and follow it in the
**OPTIMIZER** tab of the web terminal.

Only a person starts a run. A run writes only inside one write request: a
list of channels, a range for each channel and a number of writes. You
approve the request, or your write switch already allows it. The search
methods come from `Xopt <https://github.com/xopt-org/Xopt>`_.

How a run goes
==============

#. **Draft.** The agent drafts a run in the chat, or you set one up in the
   tab. A draft writes nothing to the machine.
#. **Review and start.** You read the stored values and click **Start run**.
#. **Write approval.** The run asks for one write request. If your write
   switch does not allow the request, you approve it first.
#. **Run.** Each evaluation writes the knobs, lets the machine settle and
   reads the objective. You can pause or cancel the run.
#. **End.** The end action runs, for example **Apply best**. A run that is
   cancelled or that fails restores nothing. The machine keeps the last point
   written.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: Run Your First Optimization
      :link: run-first-optimization
      :link-type: doc
      :shadow: md

      A first run on the Virtual Accelerator. Ask the agent for a draft,
      review it, start it and read the result.

   .. grid-item-card:: The OPTIMIZER Tab
      :link: optimizer-tab
      :link-type: doc
      :shadow: md

      Each screen of the tab: the review of a draft, the set-up form, a live
      run, the outcome and the past runs.

   .. grid-item-card:: Set Up the Optimizer
      :link: set-up
      :link-type: doc
      :shadow: md

      Turn the optimizer on in a profile, write an environment file for your
      machine and learn what bounds the writes of a run.

.. seealso::

   :doc:`/how-to/web-terminal/panels`
      The panels of the web terminal, the **OPTIMIZER** tab included.

   :ref:`web-terminal-approve-program`
      How to approve or decline the write request of a run.

   :doc:`/how-to/control-systems/use-virtual-accelerator`
      The simulated machine that the tutorial runs against.

.. toctree::
   :hidden:

   run-first-optimization
   optimizer-tab
   set-up
