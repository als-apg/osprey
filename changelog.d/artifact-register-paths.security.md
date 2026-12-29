`artifact_register` takes a file only from the project, the agent data or the
temporary folder, and never an env file, as the plot tools do. Before, the
agent could copy any file the server can read into the gallery or a chat.
`create_document` compiles without the server's credentials in its environment,
and its LaTeX source cannot read files outside its build folder.
