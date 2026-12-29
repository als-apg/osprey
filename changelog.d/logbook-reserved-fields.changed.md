**Breaking change:** a logbook adapter may no longer declare an entry field
named `screen_records`, or a `facet: true` field named `channel`: ARIEL uses
both names itself. ARIEL refuses such a declaration when the entry form opens or
an entry is written; rename the field in the adapter.

Upgrade entry: deployment/047-renamed-package-names
