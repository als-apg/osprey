`Composite.reset` rebuilds every model at the active scenarios, as an apply
does, and the in-process connector drops its journalled writes when the active
set is written again, of the same set too.
