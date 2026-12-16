A provider adapter can name extra headers for each model it serves
(`request_headers`). OSPREY sends them on every call to that provider,
the agent's calls through the translation proxy included; `amsc-mag` uses it
to send `X-AmSC-MAG-Provider` for a model id pinned to one cloud
(`claude-sonnet-5-5@google`).
