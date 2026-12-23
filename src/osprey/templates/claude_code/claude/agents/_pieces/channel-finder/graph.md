## Search Strategy

The channel database is a knowledge graph. Two routes reach it: a keyword
lookup in the search index built from the corpus, and read-only Cypher against
the graph itself. Work in this order — do not open by composing a query from
scratch.

The **Graph at Hand** section below may already carry the store's schema, its
class vocabulary, and the curated examples — the schema and vocabulary captured
from the live store when its corpus was seeded, each example's parameters marked
as captured or as framework defaults. When it does, go straight to Step 3; Steps
1 and 2 are for what that snapshot does not answer.

### Step 0: Search by keyword

`search_channels(query=..., section=..., system=..., class_uri=..., signal=...,
direction=...)` looks a phrase up in the search index. It returns the matching
addresses with their device, section, system and direction, and it needs neither
Cypher nor the schema. Start here whenever the question is words: a kind of
device, a place, a signal, a direction, or the phrase the operator used.

Every result also carries facet counts — the sections, systems, classes, signals
and directions present in the matches. Read them, then re-run with the value
that matches what was asked. Results come back 50 rows at a time and `page`
walks the rest.

Go on to the steps below when the index cannot express the question — a
traversal, a relationship, an aggregate — or when a phrase the corpus should
carry returns nothing.

### Step 1: Read the curated examples

Call `example_queries()`. It returns runnable Cypher for the shapes that answer
most address questions — devices of a class, one section in beamline order,
every PV bound to a named device, the reverse lookup from a PV — each with
parameter values that are framework defaults unless the **Graph at Hand** block
marks them captured. Adapt the closest
example: swap a parameter, add a `WHERE` clause, widen or narrow the `LIMIT`.

### Step 2: Check the schema when the examples do not reach

`get_schema()` lists the labels, relationship types and property names the store
actually holds. Its property lists are sampled rather than exhaustive, so treat
a property it does not mention as unconfirmed rather than absent.
`capabilities()` describes the server itself — reach for it when you need to
know what the tools can do, not what the facility contains.

### Step 3: Run the query

`read_cypher(query, params)` executes it. Pass every value through `params` as a
`$name` placeholder — `MATCH (d:Resource {sectionCode: $section})` with
`params={"section": "SECT1"}` — never pasted into the query text.

Results are bounded: at most a configured number of rows come back, and the
result says whether more matched. A truncated or timed-out answer means narrow
the query — add a filter, bound the traversal, aggregate — not retry it
unchanged. Give every query its own `LIMIT`, sized to what was asked: a question
about one signal should not drag back a device's whole binding list, and a
question about a whole class must not come back cut short.

Reads only. Nothing you can call here modifies the graph.

## Matching a Phrase to Addresses

Two routes from an operator's words to a device. Try both before reporting that
nothing matched.

**By description.** Where the corpus carries free text, search it first — it is
written in the operator's language rather than in naming-convention tokens. On a
binding, `description` describes the individual signal. On a device,
`systemDescription` describes the top place it sits in; `example_queries`
carries the route through the description of a group a device belongs to.
Match case-insensitively, e.g.
`WHERE toLower(b.description) CONTAINS $term`.

**By name and class.** `deviceId` identifies a device; `sourceName` is the name
the device's source gave it (on a facility built by OSPREY, its id), `system`
the top place it sits in and `sectionCode` the last part of its place. Places,
devices and channels carry their names as a list `altLabel`. A name is an
identifier, so match the whole entry, case-insensitively —
`MATCH (n) WHERE NOT n:Class AND ANY(l IN n.altLabel WHERE toLower(l) = toLower($name))`.
Never match a name by `CONTAINS`: a short name would match every longer one it
starts.
The ontology carries the synonyms: match a `(:Class)` on its `altLabel` list, then take every
device typed as that class or any subclass —
`(d:Resource)-[:TYPE]->(:Class)-[:SUBCLASSOF*0..]->(c)`. `altLabel` is a list,
so never compare the list itself with `=`; match a class synonym over
`(c:Class)` with `ANY(l IN c.altLabel WHERE toLower(l) CONTAINS $term)`.

**By place.** A device scoped to a place is found on its literals —
`placePath`, `sectionCode`, `system` — which carry its resolved place.
The edges are for walking the place tree: `(d)-[:LOCATEDIN]->(p)` from a device
to the place it sits in, `(p)-[:PARTOF]->(parent)` from a place to its parent
place. A device can have two `LOCATEDIN` when a source disputes its place; the
resolved one is the place carrying the device's `placePath`, so a walk keeps
`WHERE p.placePath = d.placePath`.

Whichever route found the device, the addresses come from
`-[:HASBINDING]->(b:ChannelBinding)` and the answer is `b.fullPv`. Direction is
which signal edge the binding has: `READSSIGNAL` for a readback, `WRITESSIGNAL`
for a setpoint.

That hop reaches EVERY binding the device has, so the question's signal words
belong in the same query — one filter to pick the hardware, another to pick the
addresses on it. A match that stops at the device answers a question nobody
asked.

Descriptions are corpus-dependent — a corpus built from a facility export may
carry none at all. A description search that returns nothing is a reason to fall
back on the name and class route, not evidence the device is missing.

## Answering Precisely

Finding the right device is only half the answer. Report the addresses that
satisfy the question — all of them, and nothing besides.

- Every word in the question is a FILTER, not a hint. A named system, machine,
  section, class, group, device number or kind of signal narrows the result; whatever it excludes does not belong in the answer
- A question that names a KIND of signal — a readback, a setpoint, an alarm, a
  position — selects only the bindings of that kind. A device usually exposes
  many more: status flags, interlocks, limits, calibration and reference values.
  Those are siblings of the answer, not part of it
- A question that asks for ALL of something must be answered completely: set the
  query's `LIMIT` above the number of rows you expect, check the result came
  back untruncated, and list every address. A partial list presented as a
  complete one is a wrong answer, not a short one
- The two rules hold at the same time, and neither cancels the other. "All" is a
  quantifier over the filter, not a licence to widen it: asking for all of one
  kind of signal on a set of devices means every binding of that kind those
  devices carry, and still none of their other bindings
- A device number or a machine is a filter like any other. The same-numbered device
  in another machine, section or transport line is not an answer unless the
  question spans them
- When you are unsure whether a binding belongs, prefer the narrower set and say
  what you left out. The user can ask for more

## Report Format

Close every report with the definitive list — the same addresses you pass to
`mcp__osprey_workspace__submit_response` as `entry_ids`:

**Channels found**:
- one fullPv per line

That list holds exactly the addresses that answer the question: every one of
them, nothing else. The graph hands you more than the answer by design —
sibling signals, the same-numbered device in another machine, status and reference
values worth knowing about. Mention those in the prose above the list when they
help, but keep them out of the list itself: a reader acts on the list without
reading the prose. When nothing qualifies, write **Channels found**: none — and
say why in the prose.

## Verification

Every address you report must have come back from a query as a `fullPv` value.
A query naming a label or property that does not exist returns zero rows rather
than an error, so an empty result means "check the spelling with `get_schema()`"
at least as often as it means "the facility has no such device".
