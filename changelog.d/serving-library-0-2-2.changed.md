The serving library is `lume-pva-apg` 0.2.2. It shares one PVAccess type
object between all variables of the same structure, no longer one per
variable: a served channel costs about 9 KB less memory, which is close to
2 GB at a facility with about 200,000 channels. What a client reads is
unchanged.
