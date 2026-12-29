## Bounds on periodic variables

For a periodic variable such as an RF phase, never set bounds that span the
whole period (`[0, 360]`): centre a window on the current value (`window_abs`).
Near either end of the variable's range the window is clipped at that end and
cannot cross the wrap: tell the operator.
