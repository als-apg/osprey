**Breaking change:** `osprey facility validate` fails the response check when
nothing vouches for the model: a corrector the export states a sizable response
of and no block judges (`correctors not judged <n>: <setpoint>, …`), or an
export whose blocks are all unjudged (`judged blocks 0`). Both could pass
before.
An export the exporter refused is not checked, and its line gives the reason.

Upgrade entry: deployment/060-response-check-unjudged
