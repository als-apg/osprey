The web terminal reads the simulator view of a project that has a simulator as
it starts, before its panel servers are launched, and the health panel runs its
first refresh once the terminal is ready instead of on the first `/checks`
request. On a large facility the first page loaded after a start then does not
wait seconds on that first read. Start-up waits at most 20 s for the view; a
read that takes longer is left running and logged. A start-up refresh that
abandoned a worker thread is not kept and suppresses nothing: the first
`/checks` answers `warming` and starts a refresh of its own.
