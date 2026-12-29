"""Which files on disk a tool may read for the agent.

A tool that copies a file into the artifact gallery hands it to a person, in a
chat conversation as a post. The agent names the path, and text it was given can
steer it, so the server checks the path. The rule is the visualization
sandbox's (``execution/sandbox_executor.py``): the project, the agent data and
the temporary directory, and no env file anywhere.
"""

import tempfile
from pathlib import Path


def readable_file(file_path: str | Path) -> Path:
    """The file *file_path* names, with every link followed.

    A relative path is anchored on the project root, not on this server's working
    directory: the agent's own code runs at the root, and the artifact store hands
    out pointers relative to it.

    Args:
        file_path: The path as the agent wrote it.

    Returns:
        The absolute path to read. The file need not exist.

    Raises:
        PermissionError: The path leads out of the readable folders or to an env
            file. It does not say whether the file exists.
    """
    from osprey_connectors.workspace import (
        load_osprey_config,
        resolve_agent_data_root,
        resolve_project_root,
    )

    project_root = Path(resolve_project_root(load_osprey_config()))
    path = (project_root / file_path).resolve()
    roots = (project_root, Path(resolve_agent_data_root()), Path(tempfile.gettempdir()))
    if not any(path.is_relative_to(root.resolve()) for root in roots):
        raise PermissionError(
            f"'{file_path}' is outside the project, the agent data and the temporary folder"
        )
    # Casefolded: on a case-insensitive filesystem ``.ENV`` opens the env file.
    name = path.name.casefold()
    if name == ".env" or name.startswith(".env."):
        raise PermissionError(f"'{file_path}' is an env file")
    return path
