**Breaking change:** A single Bluesky plan lane now reports the machine its
plans run on, and no lane borrows the deployment's target any more. Two
shapes must add `services.bluesky.target` (`live`, `va` or `standin`) to the
profile's `config:` before they build again: a lane whose Channel Access
address comes from the host through `services.bluesky.env`, and a lane
fronting `bluesky.external`. A lane beside a deployed virtual accelerator
now serves `va` even on a `live` deployment. A build also refuses
`EPICS_CA_NAME_SERVERS` or `EPICS_CA_ADDR_LIST` in `services.<lane>.env` on a
lane it addresses itself.
