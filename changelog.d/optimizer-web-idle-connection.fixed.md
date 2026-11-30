A panel that polls its backend every few seconds, such as the OPTIMIZER
panel, no longer shows `Service unreachable` or `Upstream connection failed`
now and then while the backend is up. The web terminal's panel proxy and the
optimizer panel's sidecar reused a connection at the moment the backend
closed it as idle, and that request got no response.
