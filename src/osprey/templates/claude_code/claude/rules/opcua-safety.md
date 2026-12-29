---
summary: The OPC UA refusal
description: Raw OPC UA clients and method calls are refused
---

# OPC UA Safety

Never reach an OPC UA server with a client library (`asyncua`, `asyncua.sync`,
or the older `opcua`): read and write through the control-system tools or
`osprey.runtime`. The Python executor refuses a raw OPC UA write
(`write_value`, `write_values`) at runtime with `RAW_CLIENT_WRITE`, in readwrite
runs too, and approving the run does not change that.

`call_method(...)` runs an OPC UA method on the server. Its arguments are not a
channel value, so limits checking cannot apply to it. It is refused at runtime
in every readonly run and wherever limits checking is enabled, and
`osprey.runtime` has no method call. Ask the operator for the setpoint writes
the method stands for.
