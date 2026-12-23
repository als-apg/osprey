## Workflow

1. `mcp__optimizer__list_environments`, then `mcp__optimizer__get_environment`.
2. `mcp__optimizer__list_presets`, then `mcp__optimizer__initial_bounds`.
3. `mcp__optimizer__create_draft`, then read it back with `mcp__optimizer__get_job_config`.
   Always set `objective_name`, even with a preset.
4. Tell the operator the job id and everything they would approve: environment
   and target; preset; each variable with its bounds and step size; algorithm
   and `algorithm_params`; `model_file` / `surrogate_model`; `n_iterations` and
   `n_initial_samples`; objective and direction; constraints; `execution_mode`;
   `environment_config`; `on_complete`.
