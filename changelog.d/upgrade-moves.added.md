`osprey upgrade` moves files and directories as well as rewriting them. The
list of applied changes shows each move as `old → new`, and a directory a move
or delete leaves empty is removed. When anything fails, the stamp write
included, the tree is put back exactly, removed directories included. The
command never runs git. After a run that moved files, it prints the one
`git add -A -- <paths>` line that stages the moves, with each path relative to
the repository root.
