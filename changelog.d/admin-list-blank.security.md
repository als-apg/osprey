A blank admin list now admits nobody to live switches and change proposals. It
used to admit every signed-in login, though no deployment `osprey build` renders
reached that case. A deployment without a login roster that is reachable from
the network (`deployment.bind_address` or `web_terminal.host`) no longer lets
its single user prepare change proposals; on loopback nothing changes.
