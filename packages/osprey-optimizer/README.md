# osprey-optimizer

The OSPREY optimizer service: Xopt-driven tuning runs against a control
system, with every write going through an OSPREY connector, so the write
switch, channel limits and `max_step` apply to each one.

An optimization environment names the setpoint channels a run may write, each
with a range and a step, and the measurements it reads. It comes from one of
three places:

- **The service's own store**: environments an admin makes in the OPTIMIZER
  panel. Each is a YAML file under `environments/` in the directory
  `OSPREY_STATE_DIR` names, and appears without a restart.
- **A YAML file** in the same format, in the directory
  `OPTIMIZER_ENVIRONMENTS_DIR` names. The files are read once per process.
- **A Python plugin** on the `osprey.optimizer.environments` entry-point group.
  Plugins are opt-in: the service loads only those named in `OPTIMIZER_PLUGINS`
  (comma-separated). A plugin must reach the machine through
  `ConnectorInterface`; that is not yet enforced for plugin code.

An environment that cannot be used is listed with the reason, and the others
stay available.

## Install

```
pip install osprey-optimizer             # models and environment files only
pip install "osprey-optimizer[service]"  # the engine and its HTTP service
```

The base install is what the OSPREY framework imports: the request, config
and status models, and the environment-file format. It does not load the
search stack. The `service` extra adds Xopt, PyTorch, BoTorch, Redis and
FastAPI, and is what the optimizer's container image installs. For a
CPU-only PyTorch, add `--extra-index-url https://download.pytorch.org/whl/cpu`.

The service app is `osprey_optimizer.api.main:app`.
