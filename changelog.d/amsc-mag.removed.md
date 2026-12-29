**Breaking change:** The `amsc-i2` provider is removed, because the American
Science Cloud i2 service behind it was discontinued. Use the Model Access Gateway
instead: provider `amsc-mag`, with its key in `AMSC_MAG_API_KEY`. `osprey upgrade`
deletes the unused `amsc-i2` block OSPREY wrote into `providers.yml` (deployment
entry `042-amsc-i2-stock-block`) and lists every other place that names the
provider or one of its models, for you to change (`043-amsc-i2-to-amsc-mag`).
Unlike `amsc-i2`, `amsc-mag` calls carry the user's identity (the
`x-litellm-end-user-id` and `x-litellm-tags` headers), so MAG's spend logs show
who made each call. `gateway: none` in the `amsc-mag` block of `providers.yml`
turns this off.

Upgrade entry: deployment/042-amsc-i2-stock-block, deployment/043-amsc-i2-to-amsc-mag
