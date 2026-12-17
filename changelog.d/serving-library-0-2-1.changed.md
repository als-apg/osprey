The serving library is `lume-pva-apg` 0.2.1. It hands an array to Channel
Access as a flat array of the wire type, no longer as a list of Python numbers:
a served frame of a million 16-bit pixels costs about 18 MB in place of 81 MB.
What a client reads is unchanged.
