**Breaking change:** The `amsc-i2` provider is removed, because the American
Science Cloud i2 service behind it was discontinued. Use the Model Access Gateway
instead: provider `amsc-mag`, with its key in `AMSC_MAG_API_KEY`. `osprey build`
refuses a deployment that still names `amsc-i2` and lists the changes to make.
