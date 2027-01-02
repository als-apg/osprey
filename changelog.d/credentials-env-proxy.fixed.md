With `HTTP_PROXY` or `HTTPS_PROXY` set and a service's address not in
`NO_PROXY`, OSPREY sent the operator secret, the dispatch worker token, the
panel token, launch tokens and the agent record's login to that proxy on
requests between its own services; those requests now go direct.
