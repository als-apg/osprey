"""Which files on disk a tool may read for the agent.

A tool that copies a file into the artifact gallery hands it to a person, in a
chat conversation as a post. The agent names the path, and text it was given can
steer it, so the server checks the path. Readable are the project, the agent data
and the temporary directory, without the deployment's own state and its secrets.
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
        PermissionError: The path leads out of the readable folders, into the
            project's ``var/`` outside the agent data, to an env file or to the
            configured private key. It does not say whether the file exists.
    """
    from osprey.utils.workspace import STATE_DIR_NAME
    from osprey_connectors.workspace import (
        dotted_config_str,
        load_osprey_config,
        resolve_agent_data_root,
        resolve_project_root,
    )

    config = load_osprey_config()
    project_root = Path(resolve_project_root(config)).resolve()
    agent_data = Path(resolve_agent_data_root()).resolve()
    path = (project_root / file_path).resolve()
    roots = (project_root, agent_data, Path(tempfile.gettempdir()).resolve())
    if not any(path.is_relative_to(root) for root in roots):
        raise PermissionError(
            f"'{file_path}' is outside the project, the agent data and the temporary folder"
        )
    if _names(path, project_root / STATE_DIR_NAME) and not path.is_relative_to(agent_data):
        raise PermissionError(f"'{file_path}' is the deployment's own state")
    name = path.name.casefold()
    if name == ".env" or name.startswith(".env."):
        raise PermissionError(f"'{file_path}' is an env file")
    private_key = dotted_config_str(config, "control_system.connector.opcua.security.private_key")
    if private_key and _names(path, project_root / private_key):
        raise PermissionError(f"'{file_path}' is a private key")
    return path


def _names(path: Path, refused: Path) -> bool:
    """Whether *path* is *refused* or inside it, in any spelling of the case.

    On a case-insensitive filesystem ``VAR/`` opens ``var/``. Only for a refusal:
    a permission is compared as spelled.
    """
    return Path(str(path).casefold()).is_relative_to(str(refused.resolve()).casefold())
