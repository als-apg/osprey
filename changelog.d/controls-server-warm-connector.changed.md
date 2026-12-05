The controls server builds its control-system connector as soon as it has started, so the first channel read no longer waits for the connector, and it no longer loads pandas at start.
