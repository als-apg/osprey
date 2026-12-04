The virtual accelerator's server process ends with status 0 after a stop it
served in full. It could end with status 134 and `FATAL: exception not
rethrown`, when the interpreter's shutdown ended a server thread inside the
server library.
