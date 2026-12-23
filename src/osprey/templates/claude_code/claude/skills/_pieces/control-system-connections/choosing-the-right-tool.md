## Choosing the Right Tool

Match the request to one tool and stop there. Reaching past the tool the request
calls for is how a single read turns into a script and a single write turns into
a sequence nobody approved.

- **One live value** — use `channel_read`. No script is needed.
- **One live write the operator asked for by name** — use `channel_write`.
- **Python analysis over data you already retrieved** — use `execute`. It needs
  no control-system access.
- **Python that must touch the control system** — use `execute` and reach the
  machine through the `osprey.runtime` API, never a protocol library directly.
