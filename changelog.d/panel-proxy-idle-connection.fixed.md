A panel that polls its backend every few seconds no longer shows
`Upstream connection failed` now and then while the backend is up. The web
terminal's panel proxy reused a connection at the moment the backend closed it
as idle, and that request got no response.
