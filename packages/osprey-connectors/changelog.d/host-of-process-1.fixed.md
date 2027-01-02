A program that runs as process 1 of its container can read and write through
connector-host children without an init process beside it. Each child took its
parent for dead and exited at once, so every call failed.
