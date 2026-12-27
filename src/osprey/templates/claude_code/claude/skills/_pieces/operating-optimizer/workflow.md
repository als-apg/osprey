## Workflow

1. `mcp__optimizer__list_environments`, then `mcp__optimizer__get_environment`.
   - The list is empty: stop, there is nothing to draft against. Tell the operator
     that an admin creates an environment in the optimizer panel. You cannot
     create, change or delete one.
   - An entry with `valid: false` is unusable: do not read it or draft against it.
     Tell the operator its `error`. An admin corrects or deletes a `stored` one in
     the panel; any other is corrected where it comes from (`source`).
2. `mcp__optimizer__list_presets`, then `mcp__optimizer__initial_bounds`.
3. `mcp__optimizer__create_draft`, then read it back with `mcp__optimizer__get_job_config`.
   Always set `objective_name`, even with a preset.
   If the draft is refused over a knob's channel limits, tell the operator the
   reason. Leave that knob out only if they agree.
4. Tell the operator the job id and everything they would approve: environment
   and target; preset; each variable with its bounds, step size and largest
   change per write (`max_steps`); algorithm and `algorithm_params`;
   `model_file` / `surrogate_model`; `n_iterations` and `n_initial_samples`;
   `writes`, the most writes the run makes; objective and direction;
   constraints; `execution_mode`; `environment_config`; `on_complete`; and
   `held_variables`, the knobs a model adds, written at their setpoint with every
   point.
   The service sets `held_variables`, `max_steps` and `writes`; you cannot. A move
   longer than a knob's largest change is made in several writes, except in a
   plugin environment: it makes every move in one write, and a search window wider
   than the largest change is refused there. In a run that writes, a knob with
   null in `max_steps` goes to each point in one write, however far, unless the
   channel limits refuse it: say so.
   An environment's ranges are what its author entered, not limits of the machine.
   No optimizer tool says which knobs have no known channel limits: tell the
   operator that the panel's review shows it. For such a knob the draft's bounds
   are the only numeric guard, so ask the operator to check them.
