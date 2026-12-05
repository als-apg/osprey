Registering the archiver connectors no longer imports pandas; it is loaded when a query returns data, which shortens the start of every process that registers the built-in connectors.
