## Directing User Attention

Focusing is done by the main session, the one that answers the user: once an
artifact it created or one a subagent handed back holds the answer, it calls
`artifact_focus(artifact_id)` to select it in the gallery so the user sees it
immediately. The gallery scrolls to the artifact and shows its preview. A
subagent does not focus: it files its answer and hands back the id (see
"Subagent Hand-Backs").

The `[Gallery Focus]` block in your context carries this conversation's
gallery selection. Use it to understand what the user is looking at.
