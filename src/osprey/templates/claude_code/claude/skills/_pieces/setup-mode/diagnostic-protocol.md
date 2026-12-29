## Diagnostic Protocol

Follow these steps in order. Do not skip steps.

### Step 1 — Inspect

Call `setup_inspect` (no arguments). This returns a full snapshot of the current configuration.

Note whether `environment` shows `OSPREY_RENDER_ZONE_READONLY=1`. That marker means this agent runs from a container image: the render is part of the image, `setup_patch` refuses every call, and Steps 4 and 5 take their container branch.

### Step 2 — Compare

Check the snapshot against the expected configuration for this deployment:

**Expected deployment profile:**
