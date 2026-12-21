`osprey sim apply` on `va` rebuilds the stored archive for the applied set: the
generated history is recomputed up to the apply time and the recorded history
is deleted, where it used to rewrite only the set's event windows.
