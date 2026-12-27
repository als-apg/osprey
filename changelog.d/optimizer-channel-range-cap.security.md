An optimizer environment whose measurements together name more than 10,000
channels, or whose channel pattern is longer than 256 characters, is now
refused. A channel range such as `{0..99999999}` used to be expanded in full,
which could exhaust the memory of the optimizer service.
