## Reuse First

When the user references previous work or wants to act on it (log it, share it,
re-analyze it), call `artifact_list()` BEFORE creating anything new. It lists
this conversation's artifacts only; if none match, say so — pass `scope="all"`
only when the user asks about earlier work. Use `tool=` or `form=` (Runs, Plots,
Trends, Tables, Documents, Dashboards, Images, Data — or a registered extension
type's key) to narrow results. Reuse existing artifact IDs rather than
recreating content. A dispatched run lists nothing: read the artifacts it was
given by their ids with `artifact_read`. `artifact_delete_all` reaches this
conversation's artifacts only; delete another's with `artifact_delete` by id.
