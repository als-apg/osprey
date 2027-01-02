An application can declare tools that act outside the control system under
`tools.confirm` in `app.yml`: every call is put to the person at the terminal
on every login, read-only and shared ones included, is never run in a dispatch
job, and is recorded like an approval. `osprey.apps.sdk.read_canopy_draft`
reads one CANOPY draft of the calling login for such a tool.
Such a tool has no display lines: a `display_lines_key` added to its built
declaration by hand refuses the call. The prompt shows the application's text
in a terminal and in the web chat, and a call whose approval hook fails is
refused.
