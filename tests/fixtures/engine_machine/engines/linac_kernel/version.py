#!/usr/bin/env python3
"""Print the version setuptools-scm derives for linac-kernel from VCS metadata.

Outside a checkout (a staged build context carries no VCS metadata) the
version is what ``SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LINAC_KERNEL`` states;
with neither, setuptools-scm refuses and the build stops.
"""

from pathlib import Path

from setuptools_scm import get_version

# meson reads the version from stdout.
print(
    get_version(
        root=str(Path(__file__).resolve().parent),
        dist_name="linac-kernel",
        search_parent_directories=True,
    )
)
