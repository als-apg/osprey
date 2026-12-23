"""What the readers of every service share: their one way to give no answer, and their login."""

from __future__ import annotations

import os
import ssl
from pathlib import Path
from typing import Annotated, TypeAlias

from pydantic import AfterValidator, Field

from osprey_connectors.v2.record import Record

__all__ = ["CaBundle", "EnvName", "Unavailable", "read_secret", "tls_context"]


class Unavailable(Record):
    """The service gave no answer, and why, in words a reader can act on.

    It is returned in place of an answer and holds no part of one, so "nobody
    answered" cannot be read as "there is nothing".
    """

    reason: str


def _absolute(path: Path) -> Path:
    if not path.is_absolute():
        raise ValueError("must be an absolute path")
    return path


#: The name of an environment variable. A login names the variable that holds its
#: secret, and never the secret.
EnvName: TypeAlias = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]

#: The one CA file trusted for a service, in place of the system's.
CaBundle: TypeAlias = Annotated[Path, Field(strict=False), AfterValidator(_absolute)]


def read_secret(name: str) -> str:
    """The secret the environment variable *name* holds.

    Raises:
        ValueError: It is not set, or is blank.
    """
    secret = os.environ.get(name, "")
    if not secret.strip():
        raise ValueError(f"environment variable {name} is not set")
    return secret


def tls_context(ca_bundle: Path | None) -> ssl.SSLContext:
    """Verified TLS, by *ca_bundle* alone or, without one, by the system's CAs.

    Raises:
        ValueError: The file cannot be loaded.
    """
    try:
        return ssl.create_default_context(cafile=ca_bundle)
    except OSError as e:
        raise ValueError(f"ca_bundle {ca_bundle} cannot be loaded: {e}") from e
