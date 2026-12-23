"""No image hands the render's ``config.yml`` to the agent's user.

``config.yml`` says what the agent may do: its write gate, its approval policy,
the paths every safety layer derives its allow and deny areas from. In the
image it is root-owned and the agent runs as ``osprey``, so the agent cannot
rewrite its own limits whatever its permission list says — the boundary is a
filesystem fact. The admin tier is where that is most tempting to undo, since
its login is the one that edits settings, so the admin tier's Dockerfile is the
one read here.

"Changes the ownership" is read widely: a ``chown``, ``chgrp`` or ``chmod``
naming the file or any directory above it (whoever owns a directory may replace
what is in it), and a ``COPY`` or
``ADD`` that sets owner or mode on what it lands. Both the Dockerfile the admin
tier really renders and the template rendered for any tier that keeps the
setup capability are checked, so neither a preset change nor a template branch
can bring the hand-over back.
"""

from __future__ import annotations

import re
import shlex
from pathlib import PurePosixPath

import pytest

from tests._builds import BuiltProject

#: The tier whose image is read.
ADMIN_TIER = "admin"

#: Commands that change who owns a file or who may write it.
OWNERSHIP_COMMANDS = frozenset({"chown", "chgrp", "chmod", "setfacl"})

#: Where the render sits under the project root in the image.
CONFIG_RELPATH = PurePosixPath("build/config.yml")

_SHELL_SEPARATORS = re.compile(r"&&|\|\||;|\|")


def _instructions(dockerfile_text: str) -> list[tuple[str, str]]:
    """``(INSTRUCTION, body)`` per instruction, continuations joined, comments dropped."""
    joined = re.sub(r"\\\n", " ", dockerfile_text)
    out: list[tuple[str, str]] = []
    for raw in joined.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        word, _, body = line.partition(" ")
        if word.isupper() and len(word) > 1:
            out.append((word, body.strip()))
    return out


def _config_path(instructions: list[tuple[str, str]]) -> PurePosixPath:
    """``config.yml`` in the image: under the project root the image works in."""
    workdirs = [body for word, body in instructions if word == "WORKDIR"]
    assert workdirs, "the Dockerfile names no WORKDIR to find the project root by"
    return PurePosixPath(workdirs[-1]) / CONFIG_RELPATH


def _reaches(target: str, config: PurePosixPath) -> bool:
    """Whether changing *target* hands over *config*.

    A directory above the file counts even without ``-R``: whoever owns or may
    write a directory may replace what is in it, and so the file itself.
    """
    path = PurePosixPath(target.rstrip("/") or "/")
    return path == config or path in config.parents


def _ownership_changes(text: str) -> list[str]:
    """Every instruction of the Dockerfile that changes ``config.yml``'s ownership."""
    instructions = _instructions(text)
    config = _config_path(instructions)
    found: list[str] = []
    for word, body in instructions:
        if word == "RUN":
            for command in _SHELL_SEPARATORS.split(body):
                try:
                    argv = shlex.split(command)
                except ValueError:
                    argv = command.split()
                found += _ownership_command(argv, config, word, body)
            if "config.yml" in body and any(cmd in body for cmd in OWNERSHIP_COMMANDS):
                found.append(f"{word} {body}")
        elif word in ("COPY", "ADD"):
            args = body.split()
            flags = [arg for arg in args if arg.startswith("--")]
            if any(flag.startswith(("--chown", "--chmod")) for flag in flags):
                sources_and_dest = [arg for arg in args if not arg.startswith("--")]
                if sources_and_dest and _reaches(sources_and_dest[-1], config):
                    found.append(f"{word} {body}")
    return sorted(set(found))


def _ownership_command(argv: list[str], config: PurePosixPath, word: str, body: str) -> list[str]:
    """``[instruction]`` when *argv* runs an ownership command reaching *config*."""
    commands = [i for i, arg in enumerate(argv) if PurePosixPath(arg).name in OWNERSHIP_COMMANDS]
    if not commands:
        return []
    rest = argv[commands[0] + 1 :]
    operands = [arg for arg in rest if not arg.startswith("-")]
    # The first operand is the owner, group, mode or ACL spec; the rest are paths.
    if any(_reaches(target, config) for target in operands[1:]):
        return [f"{word} {body}"]
    return []


# ---- the checker itself ---- #


class TestTheCheckFindsAHandOver:
    """Each shape of hand-over is caught, and the shapes the image does use are not."""

    BASE = "FROM python:3.12\nCOPY . /app/p/\n{line}\nWORKDIR /app/p\n"

    @pytest.mark.parametrize(
        "line",
        [
            "RUN chown osprey:osprey /app/p/build/config.yml",
            "RUN chown -R osprey:osprey /app/p",
            "RUN chown -R osprey /app/p/build/",
            "RUN chgrp osprey /app/p/build/config.yml",
            "RUN chmod 666 /app/p/build/config.yml",
            "RUN chmod -R a+w /app/p/build",
            "RUN mkdir -p /x && chown osprey /app/p/build/config.yml",
            "RUN find /app/p/build -name config.yml -exec chown osprey {} +",
            "COPY --chown=osprey:osprey . /app/p/",
            "COPY --chmod=777 build/ /app/p/build/",
            "RUN chown osprey /app/p/build",
        ],
    )
    def test_a_hand_over_is_reported(self, line: str):
        assert _ownership_changes(self.BASE.format(line=line)) != []

    @pytest.mark.parametrize(
        "line",
        [
            "RUN chown -R osprey:osprey /app/p/var",
            "RUN chmod +x /app/p/build/entrypoint.sh",
            "COPY --chown=osprey:osprey seed.json /home/osprey/",
        ],
    )
    def test_state_zone_ownership_is_not(self, line: str):
        assert _ownership_changes(self.BASE.format(line=line)) == []


# ---- the images ---- #


@pytest.mark.slow
def test_the_admin_tier_image_leaves_config_yml_root_owned(built_demo: BuiltProject):
    """The admin tier as the demo preset renders it."""
    render = built_demo.build_dir / f"{built_demo.repo.name}-{ADMIN_TIER}"
    dockerfile = render / "Dockerfile"
    assert dockerfile.is_file(), sorted(p.name for p in built_demo.build_dir.iterdir())
    assert _ownership_changes(dockerfile.read_text()) == []


def test_a_setup_capable_tier_template_leaves_config_yml_root_owned():
    """The template for any tier that keeps the setup capability, not only today's admin."""
    from tests.cli.test_dockerfile_template import _render_template

    text = _render_template(project_name="synthetic-admin", is_setup_patch_capable=True)
    assert _ownership_changes(text) == []
