The `demo` preset now deploys the optimizer: a project made with `osprey init
--preset demo` comes up with the optimizer service, the agent's `optimizer`
server, the OPTIMIZER tab for the readwrite and admin logins, and two
environments that correct the storage ring's orbit on the simulator. `osprey
init` seeds the environment files into `optimizer/environments/` on a
repository's first materialization only, so `--force` never replaces them. The
first `osprey up` builds the optimizer image, which carries a CPU build of
PyTorch.
