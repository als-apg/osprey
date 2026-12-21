

### Step 2: Navigate level by level

For each level in the hierarchy, top to bottom:
1. Call `get_options(level, selections)` to see available options
2. Select the option(s) that match the user's query
3. Add your selection to the selections dict and move to the next level
