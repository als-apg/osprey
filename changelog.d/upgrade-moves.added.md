`osprey upgrade` moves files and directories as well as rewriting them. The
list of applied changes shows each move as `old → new`, and a directory a move
or delete leaves empty is removed. When anything fails, the stamp write
included, the tree is put back, removed directories included, and a path that
cannot be put back is named. The run prints the note of each entry it applies.
The command never runs git. After a run that moved files, it prints the one
line that stages the moves, `git rm -rq --cached --ignore-unmatch -- <old
places> && git add -A -- <new places>`, with each path relative to the
repository root. It also works for files git never tracked. A file git ignores
at its new place is not staged: git names it and stages the rest.
