"""Signatures: how one part of the write path knows what another one said.

``python -m osprey_connectors.v2.signing KEY_FILE`` makes a key, when the file is not
there, and prints its public half, by which others know what it signed.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Annotated, TypeAlias, TypeVar

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from pydantic import Field, ValidationError

from osprey_connectors.v2.record import Record

__all__ = ["PublicKey", "Signed", "SigningKey"]

_RecordT = TypeVar("_RecordT", bound=Record)

#: The public half of a key, in hexadecimal.
PublicKey: TypeAlias = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def _signed_bytes(kind: type[Record], text: str) -> bytes:
    """What is signed: the kind is part of it, so one record never passes for another."""
    return f"osprey {kind.__name__}\n{text}".encode()


class Signed(Record):
    """A record and its signature. The record is read by :meth:`open`, which checks it."""

    text: str
    signature: Annotated[str, Field(pattern=r"^[0-9a-f]{128}$")]

    def open(self, kind: type[_RecordT], key: PublicKey) -> _RecordT:
        """The record inside, as the holder of *key* signed it.

        Raises:
            ValueError: They did not, or it is another kind of record.
        """
        public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(key))
        try:
            public.verify(bytes.fromhex(self.signature), _signed_bytes(kind, self.text))
            return kind.model_validate_json(self.text)
        except InvalidSignature:
            raise ValueError(f"the signature on the {kind.__name__} is wrong") from None
        except ValidationError as e:
            raise ValueError(f"the {kind.__name__} cannot be read: {e}") from None


class SigningKey:
    """A key to sign with. Without a file it is a new one and lasts as long as the process."""

    def __init__(self, path: Path | None = None) -> None:
        self._private = Ed25519PrivateKey.generate() if path is None else _kept(path)
        self.public: PublicKey = self._private.public_key().public_bytes_raw().hex()

    def sign(self, record: Record) -> Signed:
        text = record.model_dump_json()
        signature = self._private.sign(_signed_bytes(type(record), text))
        return Signed(text=text, signature=signature.hex())


def _kept(path: Path) -> Ed25519PrivateKey:
    """The key in the file at *path*, which only its owner may read; made when missing."""
    if not path.exists():
        fresh, name = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fresh, "w") as file:
                file.write(Ed25519PrivateKey.generate().private_bytes_raw().hex())
            os.link(name, path)  # whole or not at all, and never over another's key
        except FileExistsError:
            pass
        finally:
            os.unlink(name)
    if path.stat().st_mode & 0o077:
        raise ValueError(f"{path} can be read by others: chmod 600 it, or make a new key")
    try:
        return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(path.read_text().strip()))
    except ValueError:
        raise ValueError(f"{path} does not hold a key") from None


if __name__ == "__main__":
    sys.stdout.write(SigningKey(Path(sys.argv[1])).public + "\n")
