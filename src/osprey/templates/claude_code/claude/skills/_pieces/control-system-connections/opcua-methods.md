`call_method(...)` runs an OPC UA method on the server. Its arguments are not
a channel value, so limits checking cannot apply to it. It is refused at
runtime in every readonly run and wherever limits checking is enabled, and
`osprey.runtime` has no method call. Ask the operator for the setpoint writes
the method stands for.
