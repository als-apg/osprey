Provider adapters can now set extra HTTP headers per model
(`request_headers`). OSPREY sends them on every call to that provider,
including the agent's calls through the translation proxy. `amsc-mag` uses
this to send `X-AmSC-MAG-Provider` when a model id names a cloud
(`claude-sonnet-5-5@google`).
