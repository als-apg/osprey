`artifact_register` takes a file only from the project, the agent data or the
temporary folder, and never an env file, the deployment's own state under
`var/` or the OPC UA private key. Before, the agent could copy any file the
server can read into the gallery or a chat. Agent code can no longer read the
private keys `osprey up` mints under `var/runtime/`, nor reach a secret or
write a protected file through a hard link. Plot code cannot read the OPC UA
private key, and its file rules now also cover `os.open`, links, renames and
deletes. `create_document` compiles without the server's credentials in its
environment, and its LaTeX source cannot read files outside its build folder.
