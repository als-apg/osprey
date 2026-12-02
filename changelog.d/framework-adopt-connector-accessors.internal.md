The framework reads the connectors through their public names instead of private
fields: a command write takes the connector's `control_target` and
`limits_validator`, the limits query reports the validator's `database_version`,
the served virtual accelerator reads the composite's `faulted` map, and a
degraded Bluesky lane builds its connector with `per_type_limits=False` rather than
clearing the type stamp afterwards. The connectors test helpers the framework's
tests load use the public spellings too.
