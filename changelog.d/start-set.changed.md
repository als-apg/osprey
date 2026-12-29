**Breaking change:** The scenarios a simulator starts with are stated only in
the profile of each deployment, as `simulation.default_scenarios`: a list, or a
map of `va` and `standin` to lists. A scenario that still states `start` or
`start_on` is refused. `osprey upgrade` deletes `start: false` and lists the
others: name the scenario in the profile before you delete the mark.

Upgrade entry: facility/013-scenario-servers-and-selections, facility/016-scenario-start-set
