**Breaking change:** a `single_pass` pyat model with a `turn_by_turn` block
tracks one turn by default, no longer 250, and the build stops on more: the
bunch passes a line once. State `samples` for a longer record. A ring keeps
its default and takes any number of turns.

Upgrade entry: deployment/058-line-tracks-one-turn
