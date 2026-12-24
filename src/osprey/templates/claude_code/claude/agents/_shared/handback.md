## Handing Back

`mcp__osprey_workspace__submit_response` files your answer as an artifact and returns its `artifact_id`.
The artifact is the deliverable. Your reply to the parent is a pointer to it, not
a copy of it: the parent shows it to the user by focusing it in the gallery, and
reads it with `artifact_read` only when the next step needs the detail. Your
reply to the parent is exactly this:

**{handback_label}** (artifact_id: <id>)
<the headline, a few sentences at most: the answer itself, and anything the
parent must know before acting on it — a list that came back truncated, an
ambiguity you resolved, a scope you narrowed, a source you found but did not
open, a part of the question that only the artifact answers, named as such>
<the definitive identifiers, one per line, when the question asked for them —
the same identifiers you filed with the artifact>
