**Breaking change:** The simulator view names the models a deployment runs simulated: `data/simulator/simulated_models.json` (was `served_models.json`, schema `osprey.facility.simulated_models/1`), the `simulated` key of each model in `variables.json` and in the facility facts (was `served`), and the mark `model not simulated` for a scenario's stopped server on a model the render does not run (was `model not served`). A view built before is refused with a message naming the new name; run `osprey build`.

Upgrade entry: none (written by the build)
