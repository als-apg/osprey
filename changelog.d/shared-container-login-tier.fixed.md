A shared container that answers for the logins it serves (a Bluesky lane, the
optimizer, an application backend that sets `drives_target`) is staged at the
highest tier a login in `control_system.login_tiers` holds, not at the root
render's `control_system.writes`. A deployment whose root render is `never`
and whose tiers lift single logins to `asked` or `allowed` had every write
through such a container refused `tier_never`, whoever asked. Each write is
still held to its owner's tier and switch; the dispatch worker keeps the tier
of the render it runs. Rebuild to restage the containers' configs.
