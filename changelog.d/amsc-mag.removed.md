**Breaking change:** The `amsc-i2` provider is gone with the American Science
Cloud i2 service it called. Its replacement is the Model Access Gateway,
provider `amsc-mag` with its key in `AMSC_MAG_API_KEY`: a deployment still
naming `amsc-i2` is refused by `osprey build` with the edits to make.
