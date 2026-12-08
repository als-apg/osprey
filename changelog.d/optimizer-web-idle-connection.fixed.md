The OPTIMIZER panel no longer shows `Service unreachable` or `Upstream
connection failed` now and then while the optimizer service is up. The
panel's sidecar reused a connection at the moment the service closed it as
idle, and that request got no response.
