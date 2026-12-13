The ARIEL logbook database no longer refuses connections on large deployments.
Its connection limit now grows with the number of web-terminal users and
dispatch workers instead of staying at PostgreSQL's default of 100, which
failed logbook searches from about 40 users on.
