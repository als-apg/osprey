**Breaking change:** OSPREY now calls its own services directly, whatever `HTTP_PROXY`, `HTTPS_PROXY`
and `NO_PROXY` say. With a service's address not in `NO_PROXY`, the operator secret, the dispatch
tokens, the panel token, launch tokens and the agent record's login went to the proxy, and the
proxy's answer was what an approval prompt showed.

Upgrade entry: deployment/061-internal-calls-go-direct
