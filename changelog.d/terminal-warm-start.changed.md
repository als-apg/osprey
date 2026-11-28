The web terminal reads the project's simulator view as it starts, before its
panel servers are launched, and the health panel runs its first refresh at
start-up instead of on the first `/checks` request. On a large facility the
first page loaded after a start no longer waits seconds on that first read. A
start-up refresh that leaves a worker thread behind does not suppress the first
refresh a request asks for.
