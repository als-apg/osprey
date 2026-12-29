**Breaking change:** the build stops on a `single_pass` pyat model whose
`turn_by_turn` block names an `injection_element` that is not the deck's first
element: the bunch would wrap around to the monitors upstream. A ring takes
any element.

Upgrade entry: deployment/058-line-tracks-one-turn
