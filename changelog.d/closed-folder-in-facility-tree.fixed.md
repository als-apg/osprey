On Python before 3.14, a facility tree with a folder the user cannot look into
no longer makes `osprey upgrade` or `osprey init` fail, or pass, depending on
the order the disk lists the tree in: the files that can be seen decide.
