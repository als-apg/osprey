The web terminal can be served under any stripped URL prefix, such as a
JupyterHub `jupyter-server-proxy` mount: set `OSPREY_TERMINAL_URL_PREFIX` to
the path browsers reach it at (e.g. `/jupyter/user/alice/proxy/<port>`). It takes
precedence over the `/u/<user>` prefix of the multi-user deployment, and the
login URL printed under `OSPREY_TERMINAL_EXTERNAL_ORIGIN` now carries the prefix.
Under it the session cookie is scoped to the prefix's path and named for it, so
on a shared hub origin it reaches no other user's server and two servers on the
same port do not overwrite each other's session.
