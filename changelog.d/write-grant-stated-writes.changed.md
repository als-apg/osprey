**Breaking change:** A queued plan asks for approval of every write its devices
make: a triggered command and a command a move fires, as well as a setpoint. So
a plan that only triggers a command waits for approval too, and must say
`"writes": True` (#2892, #2893).

Upgrade entry: deployment/051-plan-declares-writes
