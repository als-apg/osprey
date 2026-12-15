An application can declare tools that act outside the control system under
`tools.confirm` in `app.yml`: every call is put to the person at the terminal
on every login, read-only and shared ones included, is never run in a dispatch
job, and is recorded like an approval. `osprey.apps.sdk.read_canopy_draft`
reads one CANOPY draft of the calling login for such a tool.
