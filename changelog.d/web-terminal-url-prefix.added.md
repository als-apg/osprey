The web terminal can be served under any stripped URL prefix, such as a
JupyterHub `jupyter-server-proxy` mount: set `OSPREY_TERMINAL_URL_PREFIX` to
the path browsers reach it at (e.g. `/jupyter/user/alice/proxy/8087`). It takes
precedence over the `/u/<user>` prefix of the multi-user deployment, and the
login URL printed under `OSPREY_TERMINAL_EXTERNAL_ORIGIN` now carries the prefix.
