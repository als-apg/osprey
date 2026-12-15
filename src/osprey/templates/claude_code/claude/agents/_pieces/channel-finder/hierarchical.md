## Navigation Process

The database uses a hierarchical naming scheme. Start by checking for prior examples,
then understand the hierarchy structure and navigate level by level.

### Step 0: Check for prior examples

Call `view_examples(keywords)` with a broad, comma-separated keyword list
extracted from the user's query (e.g. "magnets, corrector, horizontal, steering").
Cast a wide net — include device types, measurement types, and synonyms.

If matching examples exist, use their selection paths directly in Step 2: a level
whose selection an example gives needs no `get_options()` call, and its selection
stays in the selections dict. If no examples match, proceed with full exploration.
