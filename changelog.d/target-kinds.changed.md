**Breaking change:** the virtual accelerator's target kind is `virtual` (was `simulator`) and its default label is Virtual; code that compares a kind with `simulator` must compare with `virtual`. The stand-in's kind is `rehearsal` wherever its block dials this deployment's own stand-in, and `real` otherwise. A process that sees no running controls server, such as the executor sandbox or a bluesky container, reads the stand-in's kind from the configuration, so every surface shows the same kind.

Upgrade entry: none (runtime behaviour)
