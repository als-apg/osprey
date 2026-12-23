"""Web-terminal roster commands for one deployment repo.

``osprey users`` is the roster half of the lifecycle surface: who has a web
terminal in this deployment, and what happens to their workspace when they
leave. The service half — start, stop, rebuild — belongs to the top-level
lifecycle verbs, and factory teardown belongs to ``osprey reset``.

Every verb here acts on the deployment repo enclosing the working directory
(``--repo`` overrides the starting point, never the walk) and reads the
rendered ``build/config.yml``, which is what the running stack was started
from. Acting on the *source* profile would let these verbs disagree with the
containers they are about to touch.

The destructive verbs keep their typed-confirmation gates: the gate lives in
:mod:`osprey.deployment.web_terminals.lifecycle` beside the removal it guards,
and these commands only forward ``--yes``.

The engines behind these verbs resolve their durable state against the working
directory, which is why :func:`_users_session` chdirs into the repo root rather
than merely passing a path. Four things resolve that way, and each of them
lands in the zone it belongs in — see :func:`_users_session` for the list.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import click

from osprey.cli.output import fail, machine_mode, note, report, warn
from osprey.cli.record_access import find_build
from osprey.cli.repo_resolver import PROFILE_FILENAME, repo_option
from osprey.cli.styles import Styles
from osprey_connectors.logger import get_logger
from osprey_facility.errors import FacilityError

logger = get_logger("users")

_archive_option = click.option(
    "--archive",
    is_flag=True,
    help="Archive a user's workspace before removing it.",
)
_purge_option = click.option(
    "--purge",
    is_flag=True,
    help="Permanently delete a user's workspace without archiving it.",
)
_yes_option = click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Assume yes to confirmation prompts.",
)


class _Repo(NamedTuple):
    """What every roster verb resolves before it runs.

    Attributes:
        root: The deployment repo root, which is also the working directory the
            verb runs in.
        config: The rendered ``build/config.yml`` the engines are handed.
    """

    root: Path
    config: str


#: The two spellings a profile's ``config:`` block can address the roster by.
#: A profile writes ``modules.web_terminals:`` as ONE literal dotted key holding
#: the whole module subtree (the presets say so in a comment, because a nested
#: ``modules:`` mapping would wholesale-replace the rendered subtree). A deeper
#: ``modules.web_terminals.users:`` key is the other legal form — the emitter
#: folds it into the subtree at render time, deeper wins.
_ROSTER_SUBTREE_KEY = "modules.web_terminals"
_ROSTER_USERS_KEY = "modules.web_terminals.users"
_ROSTER_SHARED_KEY = "modules.web_terminals.shared"


def _check_archive_purge(archive: bool, purge: bool) -> None:
    """Reject ``--archive --purge``: a workspace is either kept or it isn't."""
    if archive and purge:
        raise click.UsageError("--archive and --purge are mutually exclusive.")


def _locate_profile_roster(config_block: Any) -> tuple[Any, Any] | None:
    """Find the ``(container, key)`` holding the roster list in a ``config:`` block.

    Returns the node the roster list is stored under and the key it is stored
    at, so the caller edits the entry the profile actually uses instead of
    adding a second one beside it. ``None`` when this profile does not spell the
    roster at all — the roster then comes from an ``extends:`` preset, and there
    is nothing here to edit.
    """
    if not isinstance(config_block, dict):
        return None
    if isinstance(config_block.get(_ROSTER_USERS_KEY), list):
        return config_block, _ROSTER_USERS_KEY
    subtree = config_block.get(_ROSTER_SUBTREE_KEY)
    if isinstance(subtree, dict) and isinstance(subtree.get("users"), list):
        return subtree, "users"
    return None


def _profile_roster_lists(profile_path: Path, user: str) -> bool:
    """Whether ``profile.yml``'s roster still names *user*."""
    import yaml

    from osprey.deployment.web_terminals.roster import _roster_entry_name

    try:
        document = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    located = _locate_profile_roster(document.get("config") if isinstance(document, dict) else None)
    if located is None:
        return False
    container, key = located
    return any(_roster_entry_name(entry) == user for entry in container[key])


def _rendered_roster_lists(config_path: str, user: str) -> bool:
    """Whether the rendered ``build/config.yml`` roster still names *user*.

    This is the roster the engine acts on, so it answers "is there anything for
    :func:`decommission_user` to do?" — distinct from what the profile says.
    """
    import yaml

    from osprey.deployment.web_terminals.roster import _roster_entry_name

    try:
        document = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    modules = document.get("modules") if isinstance(document, dict) else None
    web_terminals = modules.get("web_terminals") if isinstance(modules, dict) else None
    roster = web_terminals.get("users") if isinstance(web_terminals, dict) else None
    return (
        any(_roster_entry_name(entry) == user for entry in roster)
        if isinstance(roster, list)
        else False
    )


def _refuse_app_card(session: _Repo, user: str) -> None:
    """Refuse *user* when either roster the verb reads names it as a shared app card.

    Runs first in every per-person verb, before any prompt, engine call or file
    edit, so a refusal touches nothing. Both rosters are asked: the rendered
    ``build/config.yml`` the engines act on, and ``profile.yml``, which the
    ``remove`` resume path reads — an app added to the profile but not yet built
    must not pass for a half-removed person. Each is judged by
    :func:`~osprey.deployment.web_terminals.roster.refuse_app_card`, the check
    the engine runs too, so the verb and its engine refuse alike. An unreadable
    file names no app.

    Raises:
        ValueError: If *user* is a shared app card; the session reports it as
            the verb's failure.
    """
    import yaml

    from osprey.deployment.web_terminals.roster import refuse_app_card

    def _load(path: Path) -> Any:
        try:
            return yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return None

    subtrees: list[Any] = []
    rendered = _load(Path(session.config))
    modules = rendered.get("modules") if isinstance(rendered, dict) else None
    if isinstance(modules, dict):
        subtrees.append(modules.get("web_terminals"))

    profile = _load(session.root / PROFILE_FILENAME)
    config_block = profile.get("config") if isinstance(profile, dict) else None
    if isinstance(config_block, dict):
        subtree = config_block.get(_ROSTER_SUBTREE_KEY)
        shared = config_block.get(_ROSTER_SHARED_KEY)
        if shared is None and isinstance(subtree, dict):
            shared = subtree.get("shared")
        # Apps only: the profile's people are not what is being asked about.
        subtrees.append({"shared": shared})

    for web_terminals in subtrees:
        refuse_app_card(web_terminals, user)


class _RosterEdit(NamedTuple):
    """The outcome of a profile roster edit.

    Attributes:
        changed: Whether ``profile.yml`` was rewritten.
        expanded_bare_entries: Whether bare-string roster entries were expanded
            into ``{name, index}`` mappings to freeze their ports. Worth telling
            the operator about: their file gained lines they did not type.
    """

    changed: bool
    expanded_bare_entries: bool


def _drop_user_from_profile_roster(profile_path: Path, user: str) -> _RosterEdit:
    """Remove *user* from the roster in ``profile.yml``, in place.

    The profile is the source of truth: a removal that edits only the rendered
    ``build/config.yml`` is undone by the next ``osprey build``, which would
    re-render the departed user straight back onto the roster and recreate their
    terminal at the next ``up``.

    The edit is made where the roster already lives rather than by writing a
    fresh ``config.modules.web_terminals.users`` key beside it. Both spellings
    render the same config — the emitter folds the deeper key into the subtree —
    but a profile carrying both lists the removed user in one place and omits
    them in the other, and deleting the seemingly-redundant key (the obvious
    tidy-up) would silently bring them back.

    Surviving entries are edited in place, never rebuilt from
    :func:`~osprey.deployment.web_terminals.roster.normalize_users`: that
    normalizer keeps only ``name``/``index`` plus three optional fields and
    drops ``render``, so writing its output back would silently re-assign every
    surviving user to the default tier.

    Indices are frozen first, exactly as the engine freezes them: a bare-string
    entry takes its list position as an explicit ``index`` so that removing an
    earlier entry cannot shift a later user's ports.

    Args:
        profile_path: The repo's ``profile.yml``.
        user: The roster name being removed.

    Returns:
        A :class:`_RosterEdit`: whether the profile was rewritten, and whether
        doing so expanded bare-string entries into mapping form.
    """
    from ruamel.yaml.comments import CommentedMap

    from osprey.utils.config_writer import load_config_document, save_config_document

    data = load_config_document(profile_path)
    located = _locate_profile_roster(data.get("config") if isinstance(data, dict) else None)
    if located is None:
        return _RosterEdit(changed=False, expanded_bare_entries=False)

    container, key = located
    roster = container[key]

    # Freeze first, drop second: an entry's index must not depend on a position
    # that the removal is about to change. Dicts are mutated in place so each
    # surviving entry keeps its own keys and its own comments.
    expanded = False
    for position, entry in enumerate(roster):
        if isinstance(entry, str):
            roster[position] = CommentedMap({"name": entry, "index": position})
            expanded = True
        elif isinstance(entry, dict) and "index" not in entry:
            entry["index"] = position

    survivors = [
        entry for entry in roster if not (isinstance(entry, dict) and entry.get("name") == user)
    ]
    if len(survivors) == len(roster):
        return _RosterEdit(changed=False, expanded_bare_entries=False)

    # Deleting from the existing list node rather than assigning a new one keeps
    # the block comment that documents the roster attached to it.
    for position in range(len(roster) - 1, -1, -1):
        entry = roster[position]
        if isinstance(entry, dict) and entry.get("name") == user:
            del roster[position]

    save_config_document(profile_path, data)
    return _RosterEdit(changed=True, expanded_bare_entries=expanded)


def _person_file(root: Path, user: str) -> Path | None:
    """*user*'s person file ``users/<user>.yml``, or ``None`` when there is none.

    A name that is not a plain file name never resolves to a path: ``remove``
    deletes what this returns.
    """
    from osprey.utils.workspace import USERS_DIRNAME

    if not user or user.startswith(".") or Path(user).name != user:
        return None
    path = root / USERS_DIRNAME / f"{user}.yml"
    return path if path.is_file() else None


def _delete_person_file(root: Path, path: Path) -> None:
    """Delete a person file and say so, naming it as the repo spells it."""
    path.unlink()
    report(f"✓ Deleted {path.relative_to(root).as_posix()}", style=Styles.SUCCESS)


def _roster_usernames(config_path: str) -> list[str]:
    """The web-terminal roster the running stack was rendered with.

    Read from the rendered ``build/config.yml`` every verb here acts through,
    normalized by the module's own normalizer so a bare-string roster and an
    explicit one answer identically. The WHOLE roster, shared cards included:
    every entry has a terminal, and a terminal needs a secret whatever
    credential opens it.

    Args:
        config_path: The rendered config, as :class:`_Repo` carries it.

    Returns:
        The usernames, empty for a deployment with no web-terminal roster.
    """
    from osprey.deployment.web_terminals.roster import normalize_users
    from osprey_connectors.config import load_project_config

    config = load_project_config(config_path)
    web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
    return [entry["name"] for entry in normalize_users(web_terminals.get("users"))]


def _removal_outcome(
    user: str,
    *,
    resuming: bool,
    archive: bool,
    purge: bool,
    kept: Sequence[tuple[str, str]],
) -> list[str]:
    """Say what a removal did to the container and volumes, for an unwritten profile.

    This decides what the failure block for an unwritten profile.yml says about
    the container runtime. A line claiming removed volumes that the runtime
    still holds sends the operator away from the resources they still have to
    deal with, so every kept volume is named with its reason and the command
    that removes it.

    Args:
        user: The username being removed.
        resuming: True when this run skipped the engine because an earlier run
            already took the user off the deployed roster.
        archive: True when ``--archive`` was given.
        purge: True when ``--purge`` was given.
        kept: The ``(subject, reason)`` pairs of every volume the runtime
            refused to remove, in the engine's order; empty when none was kept.

    Returns:
        The ``Done:``/``Not done:`` lines, in the order they are printed.
    """
    if resuming:
        return [
            "Done: nothing in the container runtime; an earlier run already took "
            f"{user} off the deployed roster."
        ]
    if kept:
        flag = "--archive" if archive else "--purge"
        return [
            "Done: the container was removed, and so was every volume not listed below.",
            *(f"Not done: {subject} is still on the host: {reason}" for subject, reason in kept),
            f"Stop whatever is using them, then `osprey users prune {flag}` removes them.",
        ]
    if archive:
        return ["Done: the container was removed, and the volumes were archived and removed."]
    if purge:
        return ["Done: the container and volumes were removed."]
    return [
        "Done: the container was removed. The volumes were kept, as no --archive or "
        "--purge was given."
    ]


def _mint_terminal_secrets(session: _Repo) -> None:
    """Establish the deploy ``.env`` terminal secret every roster user needs.

    The same mint ``osprey up``'s preflight runs, called from the roster verbs
    that make a user's terminal real before a deploy does: a workspace seeded
    for someone with no secret comes up as a terminal nginx cannot reach.
    Idempotent — an established secret is never rewritten — so a verb that runs
    it on an unchanged roster writes nothing.

    Unlike the deploy path this does NOT gate: these verbs are not what brings
    the stack up, and refusing to seed a workspace over a secret ``osprey up``
    will mint (or refuse on) itself would block the operator from the wrong
    place. A failure that leaves a user without a secret is reported by the mint
    and caught by that deploy gate.

    Args:
        session: The resolved repo — the root the ``.env`` lives at, and the
            rendered config the roster is read from.
    """
    from osprey.deployment.web_terminals.auth_credentials import ensure_terminal_secrets

    ensure_terminal_secrets(session.root, _roster_usernames(session.config))


def _purge_terminal_secret(session: _Repo, user: str) -> None:
    """Drop one departed user's terminal secret from the deploy ``.env``.

    Reported, never raised. By the time this runs the user's containers and
    volumes are already gone, so letting an unwritable ``.env`` abort the verb
    would report the opposite of what happened — and the leftover is a variable
    an operator can delete in one line, which the warning names.

    Skipped entirely when a SURVIVING roster user shares the departing user's
    env-var suffix (``alice-b`` and ``alice_b`` both key
    ``OSPREY_TERMINAL_SECRET_ALICE_B``). Purging there would lock out a user who
    is still on the roster, which is worse than the stale value it would clean
    up. Such a roster cannot be minted for at all — ``ensure_terminal_secrets``
    refuses it — so this only ever fires on a hand-placed value, but "only
    reachable by hand" is not a reason to delete a live user's key. If the
    roster cannot be read the purge proceeds: an unreadable rendered config is
    not evidence of a collision, and skipping on it would leave every removal's
    secret behind.

    Args:
        session: The resolved repo; the ``.env`` sits at its root.
        user: The username whose secret is being removed.
    """
    from osprey.deployment.web_terminals.auth_credentials import (
        purge_terminal_secret,
        terminal_secret_var,
    )
    from osprey_connectors.dotenv import ENV_LOCAL_FILENAME

    variable = terminal_secret_var(user)
    try:
        survivors = [name for name in _roster_usernames(session.config) if name != user]
    except Exception as exc:  # advisory read; see the docstring
        logger.debug(f"Roster collision check skipped for {user!r}: {exc}")
        survivors = []
    shared_with = [name for name in survivors if terminal_secret_var(name) == variable]
    if shared_with:
        warn(
            f"{user}'s terminal secret was left in place: {', '.join(shared_with)} shares it",
            f"{', '.join(shared_with)} maps onto the same {variable}, and is still on the "
            "roster. Removing the value would lock them out of their own terminal.\n"
            "Rename one of those users so each has a variable of their own, then delete "
            "the old value by hand.",
        )
        return

    try:
        purge_terminal_secret(user, session.root)
    except OSError as exc:
        warn(
            f"{user}'s terminal secret could not be removed from this repo's .env",
            f"{exc}\nEverything else about the removal succeeded. The stale value would "
            "be inherited by a re-added user of the same name.\n"
            f"Delete {variable} from {session.root / ENV_LOCAL_FILENAME} by hand.",
        )


def _purge_orphan_terminal_secrets(session: _Repo) -> None:
    """Drop terminal secrets belonging to nobody on the current roster.

    ``prune``'s counterpart to :func:`_purge_terminal_secret`, and reported
    rather than raised for the same reason: the destructive half has already
    run.

    Args:
        session: The resolved repo — the ``.env`` at its root, and the rendered
            config naming who is still on the roster.
    """
    from osprey.deployment.web_terminals.auth_credentials import (
        TERMINAL_SECRET_VAR_PREFIX,
        purge_orphan_terminal_secrets,
    )
    from osprey_connectors.dotenv import ENV_LOCAL_FILENAME

    try:
        purge_orphan_terminal_secrets(session.root, _roster_usernames(session.config))
    except OSError as exc:
        warn(
            "Terminal secrets for pruned users could not be removed from this repo's .env",
            f"{exc}\nEverything else about the prune succeeded. A stale value would be "
            "inherited by a re-added user of the same name.\n"
            f"Delete the {TERMINAL_SECRET_VAR_PREFIX}* entries for departed users from "
            f"{session.root / ENV_LOCAL_FILENAME} by hand.",
        )


@contextmanager
def _users_session(repo: Path | None, *, announce: bool = True) -> Iterator[_Repo]:
    """Resolve the deployment repo, then run one roster verb inside it.

    Changes into the repo root for the duration, because the roster engines
    resolve what they touch against the working directory rather than against
    the config path they are handed. Four things resolve that way:

    1. The root ``.env`` — ``users env``'s default secrets source, and the
       file the plaintext-password warning reads. Correct at the repo root:
       per TR-3 that single ``.env`` is what the containers mount.
    2. ``.env.auth``, the web terminals' credential store. Compose resolves
       every relative path a compose file spells — the sidecar's ``env_file:``
       among them — against the pinned compose *project directory*, which is the
       repo root, so the repo root is this file's correct home even though the
       compose file that names it is rendered a level down in ``build/``.
    3. ``--archive`` tarballs, written to ``var/web_terminal_archives``. An
       archived workspace is durable state, so it belongs in the ``var/`` zone
       and not in the tracked source zone at the repo root.
    4. The rendered web-terminal artifacts — ``docker-compose.web.yml`` and its
       ``nginx/`` subtree, re-rendered by ``remove`` and read back by the nginx
       reload and the sidecar recreate. These live under ``build/``, and every
       writer and reader of them resolves that destination from the repo root
       rather than from a bare relative path:
       :func:`~osprey.deployment.web_terminals.artifacts.write_web_terminal_artifacts`
       writes into ``<repo>/build``, and
       :func:`~osprey.deployment.web_terminals.provision.web_stack_compose_cmd`
       addresses the file under ``build/`` off the same pinned root. So the
       re-render and the reload act on exactly the files the running stack was
       started from.

    Args:
        repo: Value of ``--repo``, or None to walk up from the working
            directory.
        announce: Print the "Web-terminal roster: VERB" banner. Off for verbs
            whose stdout is data, such as ``env``.

    Yields:
        The repo root and the rendered ``build/config.yml``, which is
        guaranteed to exist.

    Raises:
        click.ClickException: If no deployment repo encloses the search start.
        RetiredRootRefused: If the repo holds something at a retired path.
        click.Abort: If the repo has no build, or the verb failed.
    """
    from osprey.repo_retired import deployment_root

    action = click.get_current_context().info_name or "users"
    # A repo holding anything at a retired path stops before its build is
    # looked for, so an unbuilt one is refused for the layout, not the build.
    repo_root = deployment_root(repo)
    build = find_build(
        repo_root, "Web-terminal users are managed through the rendered config the stack runs from."
    )
    if build is None:
        raise click.Abort()
    repo_root, config_path = build

    if announce:
        report(f"Web-terminal roster: {action} in {repo_root}")

    # Restored afterwards so a verb cannot leave the process somewhere else than
    # it was invoked from. Nothing here defers work past the yield, so the
    # restore is invisible to the engines.
    previous_cwd = Path.cwd()
    try:
        os.chdir(repo_root)
        # The verb is the entry point for this repository: the root group loaded
        # the chain of the directory the command started in, and reading the
        # rendered config never loads one.
        from osprey_connectors.config import load_project_dotenv

        load_project_dotenv(repo_root)
        yield _Repo(root=repo_root, config=str(config_path))
    except (click.Abort, click.ClickException, FacilityError):
        raise
    except KeyboardInterrupt:
        warn("Operation cancelled by user")
        raise click.Abort() from None
    except Exception as e:
        cause = str(e)
        if os.environ.get("DEBUG"):
            import traceback

            cause = f"{cause}\n{traceback.format_exc()}"
        fail(f"{action} failed", cause)
        raise click.Abort() from None
    finally:
        os.chdir(previous_cwd)


def _table(rows: Sequence[Sequence[str]], *, indent: str = "  ") -> None:
    """Print rows as aligned columns, the first row bold."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for number, row in enumerate(rows):
        line = indent + "  ".join(
            cell.ljust(width) for cell, width in zip(row, widths, strict=True)
        )
        report(line.rstrip(), style=Styles.BOLD if number == 0 else None)


def _card_row(card: dict[str, Any], *, live: bool) -> list[str]:
    """One card's cells for the people and apps tables."""
    who = card["identity"] or card["display_name"] or "—"
    opened_by = card["opened_by"]
    if card["control_identity"]:
        opened_by += f"  (control id: {card['control_identity']})"
    row = [
        card["name"],
        who,
        card["render"] or "—",
        card["writes"] or "—",
        str(card["port"] or "—"),
    ]
    if live:
        row += [card["state"] or "—", _sign_in_cell(card["last_sign_in"])]
    return [*row, opened_by]


def _sign_in_cell(when: str | None) -> str:
    """A record timestamp in UTC to the minute, or a dash when the record has none."""
    if not when:
        return "—"
    moment = datetime.fromisoformat(when).astimezone(UTC)
    return moment.strftime("%Y-%m-%d %H:%M")


def _own_file_cell(card: dict[str, Any], not_built: Sequence[str]) -> str:
    """A person's own settings file, flagged when the last build did not render it."""
    if not card["own_file"]:
        return "—"
    own_file = str(card["own_file"])
    return own_file + (" (not built yet)" if card["name"] in not_built else "")


def _print_roster(document: dict[str, Any]) -> None:
    """The cards tables, the access grid and the footer."""
    auth = document["auth"]
    live = "live" in document
    sign_in = auth["method"] + (f" (claim {auth['claim']})" if auth["claim"] else "")
    report(
        f"{document['deployment']} · sign-in: {sign_in} · default tier: {document['default_tier']}"
    )
    columns = ["render", "writes", "port"]
    if live:
        columns += ["state", "last sign-in (UTC)"]
    columns.append("opened by")
    not_built = document["own_files_not_built"]
    for title, kind, label in (("PEOPLE", "user", "identity"), ("SHARED APPS", "app", "title")):
        cards = [card for card in document["cards"] if card["kind"] == kind]
        if not cards:
            continue
        header = ["card", label, *columns]
        rows = [_card_row(card, live=live) for card in cards]
        if kind == "user" and any(card["own_file"] for card in cards):
            header.append("own file")
            rows = [
                [*row, _own_file_cell(card, not_built)]
                for row, card in zip(rows, cards, strict=True)
            ]
        report("")
        report(title)
        _table([header, *rows])

    if not auth["enforced"]:
        report("")
        report(
            f"ACCESS is not enforced under auth.method {auth['method']}: "
            + (
                "anyone who reaches the front door opens every card."
                if auth["method"] == "none"
                else "a card opens to whoever holds its URL."
            )
        )
    elif document["people"]:
        shared = [card["name"] for card in document["cards"] if card["shared"]]
        rows = [["WHO CAN OPEN WHAT", "render", "own", *shared]]
        for person in document["people"]:
            opens = person["opens"]
            cells = ["●" if name in opens else "·" for name in [person["name"], *shared]]
            rows.append([person["name"], person["render"] or "—", *cells])
        report("")
        _table(rows, indent="")
        off_roster = document["off_roster"]
        if off_roster:
            for name, members in off_roster.items():
                report(f"off the roster: {name} also opens to {', '.join(members)}")
        else:
            report("not on the roster: nothing")
    if not_built:
        report("")
        report(
            f"not built yet: {', '.join(not_built)} (the last build's renders disagree "
            "with users/; run `osprey build`)"
        )
    if document["unused_tiers"]:
        names = ", ".join(document["unused_tiers"])
        report("")
        report(f"unused tiers: {names} (renders, no login runs it)")
    if live and not document["live"]["sign_ins_available"]:
        report("")
        report("last sign-in: unavailable (no running agent record answered)")


def _print_one(document: dict[str, Any], name: str) -> None:
    """One login's reach, or who may open one card."""
    person = next((p for p in document["people"] if p["name"] == name), None)
    card = next(c for c in document["cards"] if c["name"] == name)
    live = "live" in document
    report(f"{name} · render: {card['render'] or '—'} · writes: {card['writes'] or '—'}")
    if card["identity"]:
        report(f"identity: {card['identity']}")
    if card["control_identity"]:
        report(f"control id: {card['control_identity']}")
    if live:
        report(f"state: {card['state'] or '—'}")
        report(f"last sign-in (UTC): {_sign_in_cell(card['last_sign_in'])}")
    if not document["auth"]["enforced"]:
        report(f"access is not enforced under auth.method {document['auth']['method']}")
        return
    if person is not None:
        report(f"opens: {', '.join(person['opens'])}")
    else:
        openers = [p["name"] for p in document["people"] if name in p["opens"]]
        report(f"opened by: {card['opened_by']}")
        report(f"logins: {', '.join(openers) or 'none'}")


@click.group()
def users() -> None:
    """Manage this repo's web-terminal users.

    A multi-user deployment gives each person on the roster their own web
    terminal, container and workspace volumes. These verbs act on that roster:
    list who can open what, remove one person, clear out the ones who already left, re-seed workspaces,
    rotate a login password, hand one person the URL that opens their terminal,
    and render the env file the terminals run with.

    Every verb acts on the deployment repo you are standing in; pass --repo to
    act on another one. The roster itself lives in the profile.

    Examples:

    \b
      $ osprey users list
      $ osprey users remove alice --archive
      $ osprey users prune --dry-run
      $ osprey users prune --purge --yes
      $ osprey users seed alice
      $ osprey users passwd alice
      $ osprey users login-url alice
      $ osprey users env --output .env.users

    Run 'osprey users VERB --help' for the options a single verb takes.
    """


# ORDER OF OPERATIONS for `remove`, and what a failure leaves behind.
#
# The engine runs FIRST, then the profile is written. That is deliberately the
# opposite of "write the reversible thing before the irreversible one", because
# the typed confirmation lives inside the engine (decommission_user gates on
# confirm_destroy after checking the roster and before any mutation). Writing
# the profile first would commit the roster edit before the operator is asked to
# type the username, so declining would leave the deployment's source of truth
# already changed — breaking the engine's guarantee that a decline is a true
# no-op. Hoisting the gate into this command would mean two typed gates that can
# drift apart, which is worse than either ordering.
#
# The failure states that follow from running the engine first:
#
#   - Gate declined, or the engine fails before mutating: nothing happened at
#     all. The profile write is never reached.
#   - The engine fails partway (it removes the rendered roster entry and
#     re-renders before touching the container): the destruction it completed
#     stands, and the profile still lists the user. Re-running this command
#     converges — the branch below sees the user gone from the rendered roster
#     but still in the profile, skips the engine, and finishes the profile
#     write. Any container or volume the interrupted run left behind is what
#     `osprey users prune` removes.
#   - The engine succeeds but the profile write fails (unwritable file, full
#     disk, a profile.yml that no longer parses): this does not fall to the
#     generic "remove failed" handler, which would read as though nothing had
#     happened. It reports what this run removed and what it kept — the
#     container, each volume the policy removed or kept, and each volume the
#     runtime refused, with the reason and the prune command that removes it —
#     then that profile.yml still lists the user and the next build would put
#     them back, followed by the two remedies, re-running the command (which
#     converges via the branch above) or editing profile.yml by hand. The
#     command still exits non-zero.
#
# So every partial state is reachable by re-running the same command, and no
# partial state silently reverts: the one outcome that must never happen — a
# profile edited for a removal the operator refused — is the one the ordering
# rules out.
@users.command()
@click.argument("user")
@repo_option
@_archive_option
@_purge_option
@_yes_option
def remove(user: str, repo: Path | None, archive: bool, purge: bool, yes: bool) -> None:
    """Remove one user's web-terminal workspace.

    Drops USER from the roster in profile.yml, removes their container, and
    applies the workspace policy: kept by default, --archive tars the volumes
    first, --purge deletes them. Destroying volumes asks you to type the
    username. Run 'osprey build' to carry the roster change into build/.

    The workspace is destroyed first, then profile.yml is updated, so:

    \b
      • Decline the typed confirmation and nothing happens at all.
      • If the run is interrupted partway, re-run this command: it detects the
        half-finished removal and completes just the profile edit.
      • If profile.yml could not be written, the command says what was removed
        and what was kept, and exits non-zero. Re-run it, or drop the entry
        from profile.yml by hand.
      • If the runtime refuses to remove a volume, the removal still
        finishes, names the volume and the reason, and exits non-zero.

    Containers or volumes an interrupted run left behind are removed by
    'osprey users prune'.
    """
    # Validated before the session so the check fires without a repo, a build,
    # or the web_terminals package being importable.
    _check_archive_purge(archive, purge)

    with _users_session(repo) as session:
        from osprey.deployment.errors import RemovalIncompleteError
        from osprey.deployment.staleness import check_drift
        from osprey.deployment.web_terminals.lifecycle import decommission_user

        # Before everything below: an app card is not a person, and none of the
        # resume probe, the engine, the `.env` purge or the profile edit may
        # act on one.
        _refuse_app_card(session, user)

        profile_path = session.root / PROFILE_FILENAME
        # A removal whose profile write never landed leaves the user off the
        # rendered roster and on the profile's. The engine has nothing left to
        # act on there and would only raise its "not present" error, so the
        # re-run skips it and finishes the half-done job. When neither roster
        # lists the user and no person file is left, the engine IS called, so
        # that its own message — the single definition of that wording — is
        # what the operator reads.
        on_rendered = _rendered_roster_lists(session.config, user)
        on_profile = _profile_roster_lists(profile_path, user)
        own_file = _person_file(session.root, user)
        if own_file is not None and not on_rendered and not on_profile:
            # Only the person file is left — a hand-edited roster, or a removal
            # from before person files existed. There is nothing for the engine
            # to decommission, and the file alone would fail the next build.
            _delete_person_file(session.root, own_file)
            return
        resuming = not on_rendered and on_profile
        incomplete: RemovalIncompleteError | None = None
        if resuming:
            warn(
                f"{user} is already off the deployed roster",
                "Completing the removal in profile.yml. Any container or volume left "
                "behind is removed by `osprey users prune`.",
            )
        else:
            # The engine, unchanged: it owns the typed confirmation and every
            # container/volume effect. Its own roster edit lands in the rendered
            # build/config.yml; that write is now redundant (the profile is what
            # the next build renders from) but harmless, since this command
            # makes the same removal in both files.
            try:
                decommission_user(
                    session.config, user, archive=archive, purge=purge, assume_yes=yes
                )
            except RemovalIncompleteError as kept_error:
                incomplete = kept_error

        # After the engine, never before it: the engine owns the typed
        # confirmation, and a declined gate must leave the deployment exactly as
        # it was. The engine's own purge reaches `.env.auth` only, so without
        # this the departed user's terminal secret would stay in the deploy
        # `.env` — inherited by a re-added same-name user whose predecessor,
        # their browser and any copy they took with them still know the value.
        _purge_terminal_secret(session, user)

        try:
            edit = _drop_user_from_profile_roster(profile_path, user)
        except Exception as exc:
            # Deliberately NOT left to the session's generic "✗ remove failed"
            # handler, which would describe the opposite of what happened: by
            # this point the destruction has succeeded and only the bookkeeping
            # failed. Every way this write can fail — an unwritable file, a full
            # disk, a profile.yml that no longer parses — leaves the same true
            # state and has the same way forward, so they are caught together.
            outcome = "\n".join(
                _removal_outcome(
                    user,
                    resuming=resuming,
                    archive=archive,
                    purge=purge,
                    kept=incomplete.left if incomplete is not None else (),
                )
            )
            fail(
                f"{user} is off the deployed roster, but this repo's profile.yml "
                "could not be updated",
                f"{exc}\n"
                f"{outcome}\n"
                f"Not done: profile.yml still lists {user}, so the next `osprey build` "
                "would put them back on the roster.\n"
                "Re-running notices the half-finished removal and only edits the "
                f"profile; failing that, delete {user}'s entry from profile.yml by hand.",
                f"re-run `osprey users remove {user}`",
            )
            raise click.Abort() from None

        if edit.changed:
            report("")
            report(f"✓ Removed {user} from the roster in {profile_path}", style=Styles.SUCCESS)
            # Only once the roster edit has landed: a person file for a name the
            # roster no longer lists fails the next build, and a later re-add of
            # the same name must start from their access level, not inherit it.
            if own_file is not None:
                _delete_person_file(session.root, own_file)
            if edit.expanded_bare_entries:
                note(
                    "The remaining roster entries were written out with explicit "
                    "'index:' values, which keeps each survivor's ports exactly where "
                    "they were."
                )
        elif resuming:
            # Unreachable in practice — `resuming` was true because the profile
            # listed the user — but a roster that changed under us must not be
            # reported as a successful edit.
            warn(f"{user} is no longer in this repo's profile.yml roster; nothing to do.")
        else:
            # Said plainly rather than passed over: the containers and volumes
            # are already gone, so silence here would leave the operator
            # believing the removal was complete while the next build re-adds
            # the user and the next up gives them a terminal again.
            warn(
                f"{user} was removed from the deployment, but this repo's profile.yml "
                "does not spell the web-terminal roster",
                "There was nothing to edit there. If the roster comes from an "
                "'extends:' preset, remove the user in the profile by hand, or the "
                "next build will restore them.",
            )

        report(check_drift(session.root).status_line)

        # The workspace's other effects and the roster edit landed; the volumes
        # the engine already named did not, and the exit status says so.
        if incomplete is not None:
            raise click.Abort()


@users.command()
@repo_option
@_archive_option
@_purge_option
@_yes_option
@click.option(
    "--dry-run",
    is_flag=True,
    help="Show what would happen without making changes.",
)
def prune(repo: Path | None, archive: bool, purge: bool, yes: bool, dry_run: bool) -> None:
    """Remove workspaces for users no longer on the roster.

    Finds containers and volumes whose user has left the roster, prints the
    plan, and asks you to type 'prune' before removing anything.
    """
    _check_archive_purge(archive, purge)

    with _users_session(repo) as session:
        from osprey.deployment.errors import RemovalIncompleteError
        from osprey.deployment.web_terminals.lifecycle import prune_users

        incomplete: RemovalIncompleteError | None = None
        try:
            prune_users(
                session.config, dry_run=dry_run, archive=archive, purge=purge, assume_yes=yes
            )
        except RemovalIncompleteError as kept_error:
            incomplete = kept_error
        if not dry_run:
            # Asked of the roster rather than of the runtime, which is what
            # makes it answerable here at all: `prune_users` discovers orphans
            # in the container runtime and reports no names back, while a
            # terminal secret keyed to nobody on the roster is stale whether or
            # not a container survived to be pruned. `--dry-run` touches
            # nothing, here as everywhere else in this verb.
            _purge_orphan_terminal_secrets(session)
        # Every orphan was handled; the volumes the engine already named are
        # still on the host, and the exit status says so.
        if incomplete is not None:
            raise click.Abort()


@users.command()
@click.argument("user", required=False)
@repo_option
def seed(user: str | None, repo: Path | None) -> None:
    """(Re)seed web-terminal workspaces from the roster.

    USER targets one user; omit it to reseed every user on the roster.
    """
    with _users_session(repo) as session:
        from osprey.deployment.web_terminals.seeding import seed_web_terminals

        # The whole roster even when USER names one person: the mint is
        # idempotent, and a secret missing for somebody else is a gap `osprey
        # up` would refuse on either way. Before the seeding, so a workspace is
        # never prepared for a terminal that has no way to be reached.
        _mint_terminal_secrets(session)
        seed_web_terminals(session.config, user)


@users.command("list")
@click.argument("user", required=False)
@click.option("--json", "as_json", is_flag=True, help="Print one JSON document on stdout.")
@click.option(
    "--live",
    is_flag=True,
    help="Add each card's container state and last sign-in, read from the running stack.",
)
@repo_option
def list_users(user: str | None, as_json: bool, live: bool, repo: Path | None) -> None:
    """Show who is on the roster and who can open which card.

    Prints every card (the people's and the shared apps'), what each runs, and a
    grid of who may open what, joined from the rendered config by the same rules
    the render and the login service apply. Reads only; changes nothing.

    Name USER to answer for one login or card: the cards a login may open, or
    the logins that may open a card.

    Examples:

    \b
      $ osprey users list
      $ osprey users list alice
      $ osprey users list --live
      $ osprey users list --json
    """
    with (
        machine_mode() if as_json else nullcontext(),
        _users_session(repo, announce=False) as session,
    ):
        from osprey.cli.profile_root import person_files
        from osprey.deployment.compose_generator import resolve_project_name
        from osprey.deployment.web_terminals.roster import login_titles_in
        from osprey.deployment.web_terminals.roster_report import (
            attach_live,
            build_roster_report,
        )
        from osprey.utils.workspace import TIERS_DIRNAME
        from osprey_connectors.config import load_project_config

        config = load_project_config(session.config)
        document = build_roster_report(
            config,
            session.root,
            project_name=resolve_project_name(config),
            shared_titles=login_titles_in(session.root / TIERS_DIRNAME),
            person_files=person_files(session.root),
        )
        if live:
            attach_live(document, config, session.root)
        if user is not None and not any(c["name"] == user for c in document["cards"]):
            fail(f"No card named {user!r}", "Run `osprey users list` for the roster.")
            raise click.Abort()
        if as_json:
            if user is not None:
                document["selected"] = user
            click.echo(json.dumps(document, indent=2))
        elif user is not None:
            _print_one(document, user)
        else:
            _print_roster(document)


@users.command("login-url")
@click.argument("user")
@repo_option
def login_url(user: str, repo: Path | None) -> None:
    """Print one user's login URL for this deployment.

    Every web terminal authenticates each request against that user's own
    operator secret, which nginx stamps on requests it has authenticated. With
    web_terminals.auth.method at 'token' — the default — nginx authenticates
    nobody and stamps nothing, so the terminal's own gate is the only one: a
    browser gets in by opening this URL once, which trades the token for a
    session cookie and redirects to the plain address.

    A user behind a login wall ('password'/'oidc') has no token URL, and this
    verb refuses for them: nginx denies the request before the app can read
    the token, so the URL would only bounce them to that page. Under 'none',
    nginx vouches for every terminal itself, so there is no login page and no
    token URL either; this verb refuses and names the terminal's plain address
    instead. Either way, it names the real address rather than printing a live
    secret that accomplishes nothing.

    The URL carries that user's secret. Treat it like a password: send it to the
    person it belongs to, over something you would send a password over, and
    give each person only their own. It stays valid until the secret is rotated
    (delete their OSPREY_TERMINAL_SECRET_* line from .env and run 'osprey up').

    Only the URL goes to stdout, so it can be piped or copied; everything else
    is written to stderr.

    Examples:

    \b
      $ osprey users login-url alice
      $ osprey users login-url alice | pbcopy
    """
    # No banner: stdout is the URL and nothing else, the same contract `users
    # env` keeps for the file it renders.
    with _users_session(repo, announce=False) as session:
        from osprey.deployment.deploy_summary import token_login_users
        from osprey.deployment.web_terminals.auth_credentials import terminal_secret_var
        from osprey.deployment.web_terminals.render import (
            _auth_tls_context,
            deployment_external_origin,
            terminal_login_url,
        )
        from osprey_connectors.config import load_project_config
        from osprey_connectors.dotenv import ENV_LOCAL_FILENAME, parse_dotenv_file

        roster = _roster_usernames(session.config)
        if user not in roster:
            # Named before the secret is looked up: a user who is not on the
            # roster has no variable to be missing, and reporting the absent
            # variable instead would send an operator to edit .env over what is
            # really a roster edit.
            known = ", ".join(roster) if roster else "(the roster is empty)"
            fail(
                f"No web-terminal user {user!r} in this deployment",
                f"{session.config} lists: {known}.\n"
                "Add them to modules.web_terminals.users in profile.yml and run "
                "`osprey build`.",
                "name a user on the roster",
            )
            raise click.Abort()

        # A user with no use for this URL has no use for it in one of two
        # shapes, and the URL would not work if they tried it either way:
        # nginx's `auth_request` denies the request before the app ever sees
        # the `?token=` under a login wall, and even after a successful
        # sidecar login the gated location forwards `Cookie ""`, so the
        # token->cookie exchange the URL exists to trigger can never apply.
        # Under `none`, nginx vouches for the terminal itself before the app
        # sees the request, so the same exchange is equally moot -- there is
        # no login page to name instead, only the terminal's own address.
        # Refused rather than caveated either way: a live operator secret
        # should not leave the deployment to accomplish nothing. The
        # predicate is the deploy summary's own, so the verb and the closing
        # card cannot disagree about who has a login page.
        config = load_project_config(session.config)
        if user not in token_login_users(config):
            try:
                origin = deployment_external_origin(config)
            except ValueError:
                origin = ""
            web_terminals = (config.get("modules") or {}).get("web_terminals") or {}
            walled = _auth_tls_context(web_terminals)["walled"]
            if walled:
                login_page = f"{origin}/auth/login" if origin else "this deployment's /auth/login"
                fail(
                    f"{user} signs in through the login page, so no token URL applies",
                    f"This deployment authenticates {user} at {login_page}; nginx refuses "
                    "the request before the app can read a ?token=, so the URL would only "
                    "land them back on that page. Set their password with "
                    f"`osprey users passwd {user}` (or, under OIDC, have them sign in "
                    "with the identity their roster entry names).",
                    "send them the login page, not a token URL",
                )
            else:
                from osprey.interfaces.common_middleware import url_mount_prefix

                terminal = f"{url_mount_prefix(user)}/"
                terminal_url = f"{origin}{terminal}" if origin else f"this deployment's {terminal}"
                fail(
                    f"{user} is reached directly, so no token URL applies",
                    f"This deployment is open (auth.method: none): nginx vouches for "
                    f"{user}'s terminal on every request, so there is no login page and "
                    f"no ?token= to trade. Open {terminal_url} directly.",
                    "open the terminal's own address, not a token URL",
                )
            raise click.Abort()

        variable = terminal_secret_var(user)
        env_path = session.root / ENV_LOCAL_FILENAME
        stored = parse_dotenv_file(env_path) if env_path.is_file() else {}
        secret = str(stored.get(variable, "") or "").strip()
        if not secret:
            # The mint runs on every `osprey up`, in every auth method, so an
            # absent value means this deployment has not been started yet (or
            # the line was removed by hand) rather than anything the operator
            # has to invent. The remedy is the mint, not a value.
            fail(
                f"No terminal secret for {user} in {env_path}",
                f"{variable} is unset or empty, so there is no URL to build. Every "
                "roster user's secret is minted during `osprey up`'s preflight.",
                "run `osprey up` (or `osprey users seed`) to mint it",
            )
            raise click.Abort()

        # The origin comes from the rendered config, so this URL is on the same
        # origin the container checks a mutating request's `Origin` against —
        # a link built from any other host would load and then refuse every
        # action taken on it.
        url = terminal_login_url(config, user, secret)

        # Context to stderr, so `osprey users login-url alice | pbcopy` copies
        # the URL and not the warning about it. `machine_mode` is what moves
        # every renderer line over; nothing here prints the secret except the
        # URL itself.
        with machine_mode():
            warn(
                f"This URL contains {user}'s terminal secret",
                "Anyone holding it has that terminal. Send it only to "
                f"{user}, the way you would send a password.",
            )
        # Through the renderer, not a raw write: this is the verb's primary
        # output and takes the report altitude like every other verb's. It
        # stays one unwrapped line — `report` prints with soft_wrap, so a long
        # origin does not get a newline folded into the middle of a URL an
        # operator is about to paste — and it is OUTSIDE the machine_mode block
        # above, so it is the only thing on stdout.
        report(url)


@users.command()
@click.argument("user")
@repo_option
def passwd(user: str, repo: Path | None) -> None:
    """Change one web-terminal user's login password.

    Prompts for the new password and ends that user's sessions. A shared card
    — one whose `access` admits anyone beyond its own user — has no password
    of its own; rotate the opener's instead.
    """
    with _users_session(repo) as session:
        from osprey.deployment.web_terminals.lifecycle import rotate_user_password

        # Before the prompt, so an app card is refused without asking for a
        # password it could never have.
        _refuse_app_card(session, user)

        # hide_input: the password is never echoed to the terminal, never
        # placed on the argv (where it would land in shell history and in
        # every `ps` listing on the host), and never logged.
        # confirmation_prompt: a mistyped password would otherwise lock the
        # user out of a terminal that was working a moment ago.
        password = click.prompt(
            f"New web-terminal password for {user}",
            hide_input=True,
            confirmation_prompt=True,
        )
        rotate_user_password(session.config, user, password)
        # Deliberately does not claim the old sessions are already dead:
        # when nothing has been deployed from this repo yet, the recreate
        # is skipped (with its own warning) and the change takes effect at
        # the next `osprey up`. Stating the consequence without asserting
        # the timing keeps this true on both paths.
        report("")
        report(f"✓ Password changed for {user}", style=Styles.SUCCESS)
        note(
            "Any session they still hold stops working as soon as the sidecar is "
            "running this change."
        )


@users.command("env")
@repo_option
@click.option(
    "--env-file",
    type=click.Path(),
    help="Single secrets file to render from (default: the repo root's .env chain)",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(),
    help="Write the result here (mode 0600) instead of to stdout",
)
def env_production(repo: Path | None, env_file: str | None, output: str | None) -> None:
    """Render .env.users to stdout or a file.

    .env.users is the env file every per-user web-terminal container runs
    with. This renders the same subset a deploy would generate, from the same
    two inputs: the rendered deploy config, and the repo root's env files
    (.env.shared then .env, so .env wins on a key both set). It applies no
    rule of its own, so a file rendered here and one generated by 'osprey up'
    cannot disagree. Pass --env-file to render from one named file instead.

    Values come only from those files, never from the surrounding environment,
    so the result depends on what is on disk and nothing else.
    An explicit --output replaces what is there, whoever wrote it. A deploy
    re-renders only a file it rendered itself and never touches one you have
    edited; it does refuse to start when such a file disagrees with .env on a
    provider key, and this verb is the remedy it names.

    Examples:

    \b
      $ osprey users env > .env.users
      $ osprey users env --output .env.users
      $ osprey users env --env-file ../secrets/prod.env
    """
    # Resolve caller-supplied paths BEFORE the session chdirs into the repo: a
    # relative path means what the operator typed it against, not whatever the
    # repo root happens to hold.
    env_file_path = Path(env_file).resolve() if env_file else None
    output_path = Path(output).resolve() if output else None

    # No banner: in the default mode stdout IS the rendered file, so anything
    # else printed there would corrupt a `> .env.users` redirect.
    with _users_session(repo, announce=False) as session:
        from osprey.deployment.web_terminals.env_production import (
            USERS_ENV_FILENAME,
            _build_env_production_subset,
            _claude_code_auth_secret_vars,
            _provider_endpoint_vars,
            render_env_users,
        )
        from osprey_connectors.config import load_project_config
        from osprey_connectors.dotenv import (
            ENV_LOCAL_FILENAME,
            ENV_SHARED_FILENAME,
            chain_files,
            merge_chain,
            parse_dotenv_file,
        )

        # The repo root, which the session has already chdir'd into: the env
        # chain and everything else durable lives there, not under build/.
        project_root = Path.cwd()
        if env_file_path is not None:
            # An explicitly named file is the whole source, chain or no chain:
            # the operator pointed at it, and rendering from something else
            # would silently answer a different question than the one asked.
            if not env_file_path.is_file():
                fail(
                    f"Cannot render {USERS_ENV_FILENAME}",
                    f"{env_file_path} does not exist.\n"
                    "Dropping the option renders from the repo root's env chain "
                    "instead.",
                    "point --env-file at the secrets file to render from",
                )
                raise click.Abort()
            dotenv = parse_dotenv_file(env_file_path)
            source_desc = str(env_file_path)
        else:
            # The merged chain, the same source a deploy derives from (see
            # ensure_env_production): `.env` wins on a key both files set, and a
            # key only the committed defaults carry still reaches the terminals.
            sources = chain_files(project_root)
            if not sources:
                fail(
                    f"Cannot render {USERS_ENV_FILENAME}",
                    f"{project_root / ENV_LOCAL_FILENAME} does not exist, and neither "
                    f"does {project_root / ENV_SHARED_FILENAME}.\n"
                    "Or point --env-file at the secrets file to render from.",
                    "create .env at the repo root",
                )
                raise click.Abort()
            dotenv = merge_chain(project_root)
            source_desc = " + ".join(str(path) for path in sources)

        deploy_config = load_project_config(session.config)

        # This verb renders the file the terminals RUN with, so it is the other
        # moment an operator prepares a terminal by hand. The mint's own line
        # goes through `machine_mode`, which sends every renderer line to
        # stderr: in the default mode stdout IS the rendered file, and one
        # promoted fact printed there would corrupt a `> .env.users` redirect.
        with machine_mode():
            _mint_terminal_secrets(session)

        required_vars, extra_vars, _keyless_vars = _claude_code_auth_secret_vars(
            deploy_config, project_root
        )
        required_url_vars, extra_url_vars = _provider_endpoint_vars(deploy_config, project_root)
        missing = {var: origin for var, origin in required_vars.items() if var not in dotenv}
        if missing:
            # Warn rather than refuse: whether an absent auth secret is fatal is
            # the deploy path's call (see ensure_env_production, which does
            # refuse). Rendering anyway is what lets an operator SEE the gap.
            needs = "; ".join(f"{origin} needs {var}" for var, origin in missing.items())
            warn(
                f"Rendering without provider auth secret(s) absent from {source_desc}",
                f"{needs}. Web terminals started with this file will fail "
                "authentication unless they authenticate another way.",
            )

        missing_urls = {
            var: origin for var, origin in required_url_vars.items() if var not in dotenv
        }
        if missing_urls:
            # Its own line, because the failure is a different one: a provider
            # that fronts a gateway with no default host resolves no endpoint at
            # all, so the container exits during startup instead of serving a
            # terminal that fails on its first prompt.
            needs = "; ".join(f"{origin} needs {var}" for var, origin in missing_urls.items())
            warn(
                f"Rendering without gateway endpoint(s) absent from {source_desc}",
                f"{needs}. Web terminals started with this file will exit at "
                "startup unless the endpoint reaches them another way.",
            )

        subset = _build_env_production_subset(
            deploy_config,
            dotenv,
            {**required_vars, **extra_vars},
            {**required_url_vars, **extra_url_vars},
        )
        # The deploy path's own renderer (readme header + quoted lines), so a
        # file rendered here and one `osprey up` generates are byte-identical.
        # The header reaches stdout too: stdout IS the file in that mode, and
        # comment lines are valid dotenv for every compose reader.
        rendered = render_env_users(subset)

        if output_path is None:
            # ALLOWLISTED raw click.echo, not a renderer primitive: stdout here
            # is a file, byte for byte, the way a `--json` verb's stdout is one
            # document. Nothing may decorate it, and nothing else may print to
            # this stream, which is why `users env` runs with `announce=False`.
            click.echo(rendered, nl=False)
            return

        # Create at 0600 from the first byte on disk rather than write-then-chmod,
        # the same convention ensure_env_production uses for this file: there is
        # no instant at which the secrets exist at a wider mode.
        fd = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        os.chmod(output_path, 0o600)
        logger.key_info("Rendered %s (mode 0600): %s", output_path, ", ".join(subset))
