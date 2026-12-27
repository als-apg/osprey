**Breaking change:** A blank `deployment.bind_address` now publishes the services on loopback, as an
unset one does. It used to publish them on every network interface.

Upgrade entry: deployment/057-blank-bind-address
