---
summary: The control-system safety core
description: Only osprey.runtime reaches hardware, no raw clients, and the write switch
---

# Control System Safety

Hardware is reached only through the control-system tools (`channel_read`,
`channel_write`) and, in Python, the `osprey.runtime` API (`read_channel`,
`write_channel`, `write_channels`). Those carry the limits check, write
confirmation, human approval and the audit record.

## No Raw Clients

Never use a control-system client library directly: Channel Access (`aioca`,
`pyepics`), pvAccess (`p4p`, `pvaccess`), Tango (`PyTango`), DOOCS
(`doocs4py`), OPC UA (`asyncua`, `opcua`) or any other. A raw read skips the
audit record; the Python executor refuses a raw put with `RAW_CLIENT_WRITE`,
even in readwrite runs and after approval. Shelled-out commands and `ctypes`
are no route either.
