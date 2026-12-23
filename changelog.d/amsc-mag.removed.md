**Breaking change:** The `amsc-i2` provider is removed, because the American
Science Cloud i2 service behind it was discontinued. Use the Model Access Gateway
instead: provider `amsc-mag`, with its key in `AMSC_MAG_API_KEY`. `osprey build` refuses a deployment whose main provider is still `amsc-i2` and
lists the changes to make. Unlike `amsc-i2`, `amsc-mag` calls carry the user's
identity (the `x-litellm-end-user-id` and `x-litellm-tags` headers), so MAG's
spend logs show who made each call. `gateway: none` under
`api.providers.amsc-mag` turns this off.
