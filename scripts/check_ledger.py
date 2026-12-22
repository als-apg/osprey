#!/usr/bin/env python3
"""Check that every ledger entry folder the framework ships meets the entry format.

Two ledgers ship: the facility row's, located by
``osprey_facility.format_stamp.FACILITY_ENTRIES``, and the deployment row's,
located by ``osprey.upgrade.stamp.DEPLOYMENT_ENTRIES``. Each is checked with
``osprey_facility.ledger.load_ledger`` as the ledger of its own row, and every
entry that loads is run on its examples with
``osprey_facility.ledger._verify_examples``, the one place entry code runs. Every
error in both is reported, one per line, each naming the entry folder and the
rule it breaks; the exit code is 1 when there is any. A ledger directory that is
absent holds no entry and passes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from osprey.upgrade.stamp import DEPLOYMENT_ENTRIES
from osprey_facility.format_stamp import FACILITY_ENTRIES
from osprey_facility.ledger import _verify_examples, load_ledger

REPO_ROOT = Path(__file__).resolve().parents[1]


def check() -> list[str]:
    """Every error in both ledgers and their examples, paths relative to the repository."""
    errors: list[str] = []
    for row, directory in (("facility", FACILITY_ENTRIES), ("deployment", DEPLOYMENT_ENTRIES)):
        entries, found = load_ledger(directory, row)
        errors.extend(found)
        for entry in entries:
            errors.extend(_verify_examples(entry))
    prefix = f"{REPO_ROOT}/"
    return [error.removeprefix(prefix) for error in errors]


def main(argv: list[str] | None = None) -> int:
    """Parse *argv*, run the subcommand, and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="check_ledger.py",
        description="Check the facility and deployment ledgers against the entry format.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("check", help="report every entry folder that breaks the format")
    parser.parse_args(argv)
    errors = check()
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
