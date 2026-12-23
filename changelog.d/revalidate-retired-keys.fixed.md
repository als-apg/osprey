`osprey init --revalidate` now renames `nominal` and `nominal_file` in imported
layers too, and lists each retired scenario key with its file as a step to do
by hand, so a tree it reports clean no longer fails `osprey build`.
