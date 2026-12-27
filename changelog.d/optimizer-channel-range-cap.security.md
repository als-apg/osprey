An optimizer environment whose measurement names more than 10,000 channels is
now refused. A channel range such as `{0..99999999}` used to be expanded in
full, which could exhaust the memory of the optimizer service.
