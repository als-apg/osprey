A Python run keeps its record, output, results and figures when its script gives
the name of a module or a builtin that the end of the run uses, such as
`signal`, `json`, `os`, `sys` or `list`, to its own data. Such a run was
reported as failed, or without its output, after it had done its work.
