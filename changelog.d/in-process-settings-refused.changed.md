**Breaking change:** The build refuses `evolve` and `response_delay_ms` on a
deployment whose `va` runs in its container, and under the stand-in's block,
where nothing reads them.

Upgrade entry: deployment/040-response-delay, deployment/041-response-delay-by-hand
