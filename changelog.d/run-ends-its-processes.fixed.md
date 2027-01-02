A Python run ends the worker processes that its script forked: after a stop, at
the time limit and when the script ends. It waits up to 5 seconds for them, and
its stderr names the workers that a script left running, or that did not end in
that time.
