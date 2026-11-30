The OPTIMIZER panel no longer shows `Service unreachable` now and then while
the service is up. The panel's sidecar reused a connection at the moment the
service closed it as idle, and that read got no response.
