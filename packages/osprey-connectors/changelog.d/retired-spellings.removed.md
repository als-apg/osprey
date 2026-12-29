**Breaking change:** a config that spells `mock`, `live_standin` or `serving: served` is refused, and `types.RETIRED_CONTROL_SYSTEM_TYPES` and `types.retired_type_message` are removed. In a deployment, `osprey upgrade` rewrites `live_standin` and `served`; then rebuild.

Upgrade entry: deployment/012-live-standin-to-standin, deployment/013-serving-served-to-container, deployment/024-live-standin-to-standin-by-hand
