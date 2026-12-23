**Breaking change:** a login file may no longer set
`control_system.target_switch.live_gateway_acknowledged`, `drain_timeout_s`,
`probe_timeout_s` or `probe_interval_s`; `osprey build` refuses them there,
naming the line, and they belong in `profile.yml`.
