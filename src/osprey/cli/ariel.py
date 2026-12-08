"""ARIEL CLI commands.

Thin CLI wrappers that delegate business logic to
``osprey.services.ariel_search.cli_operations``.

See 04_OSPREY_INTEGRATION.md Sections 13 for specification.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import click

# Import get_config_value at module level for easier patching in tests
from osprey_connectors.config import get_config_value

from . import output
from .retired import retired_web_command

if TYPE_CHECKING:
    from datetime import datetime

    from osprey.services.ariel_search.cli_operations import BackfillResult
    from osprey.services.ariel_search.exceptions import ModuleConfigError, StoreSilentError


#: Seconds a command gives the ARIEL store to answer when it opens it. The
#: commands state this one number and hand it down; nothing below them holds
#: one. It bounds the open only: a sync or an enhance pass runs as long as its
#: work takes once the store has answered.
_STORE_DEADLINE_S = 30.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _emit_json_document(payload: object) -> None:
    """Write *payload* to stdout as one JSON document and nothing else.

    This module's machine-output seam, in the shape
    :func:`osprey.health.render.render_json` established: it writes at the
    stream rather than through the renderer, so no human line can reach the
    document. Everything human a ``--json`` run produces goes to stderr
    instead, because the caller holds
    :func:`~osprey.cli.output.machine_mode` open around the whole body.

    :param payload: The already-assembled result to serialize.
    """
    sys.stdout.write(json.dumps(payload, indent=2))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _load_ariel_config() -> dict:
    """Load ARIEL config dict, raising SystemExit if missing."""
    config_dict = get_config_value("ariel", {})
    if not isinstance(config_dict, dict) or not config_dict:
        output.fail(
            "ARIEL is not configured in config.yml",
            None,
            "add the `ariel` settings under `config:` in profile.yml, then run `osprey build`",
        )
        raise SystemExit(1)
    return config_dict


def _ariel_section() -> dict[str, object]:
    """Load the ``ariel`` config section for a command that reports its absence itself.

    Unset or empty reads as ``{}``. A section that is set but is not a mapping
    exits, naming the key, rather than reaching the command as some other shape.
    """
    section = get_config_value("ariel", {})
    if not section:
        return {}
    if isinstance(section, dict):
        return section
    output.fail(
        f"ariel in config.yml must be a mapping, got {type(section).__name__}",
        None,
        "fix the `ariel` settings under `config:` in profile.yml, then run `osprey build`",
    )
    raise SystemExit(1)


def _config_dir() -> Path | None:
    """Return the directory of the config.yml this CLI run is reading.

    A relative ``ariel.vocabulary.path`` names a file of that config's render
    or project (the shared resolver anchors it), not one in whatever
    directory the operator happened to run from — so every process reading the
    same config finds the same vocabulary file. Delegates to the framework rule
    rather than restating it.

    The config this run loaded answers first, so a vocabulary named in the
    render of the enclosing repo resolves the same from the repo root as from
    any directory inside it.

    Returns:
        The config's parent directory, or None when it cannot be determined, in
        which case the shared resolver falls back to its own rule.
    """
    from osprey.utils.config_paths import resolve_config_dir
    from osprey_connectors.config import default_config_path

    loaded = default_config_path()
    return Path(loaded).parent if loaded else resolve_config_dir()


def _report_vocabulary(vocabulary: dict | None) -> None:
    """Print the one-line vocabulary verdict of ``osprey ariel status``.

    Args:
        vocabulary: The ``vocabulary`` block of the status result, or None when
            the result predates it (nothing is printed then).
    """
    if not vocabulary:
        return
    status = vocabulary.get("status")
    expansion = vocabulary.get("entry_expansion") or {}
    if status == "ok":
        detail = f"{vocabulary.get('concepts', 0)} concepts"
        if expansion.get("active"):
            detail += f", entries expanded, key {expansion.get('key')}"
        output.report(f"Vocabulary: OK ({detail})")
    elif status == "invalid":
        count = len(vocabulary.get("errors") or [])
        output.report(f"Vocabulary: INVALID ({count} errors). Run: osprey ariel vocab-check")
    else:
        output.report("Vocabulary: disabled")
        if expansion.get("configured"):
            output.warn(
                "ariel.vocabulary.expand_entries is on and has no effect while "
                "ariel.vocabulary.enabled is false"
            )


_SCHEMA_BEHIND = "schema behind code: run osprey ariel migrate"


def _report_attachments(attachments: dict | None) -> bool:
    """Print the attachments section of ``osprey ariel status``.

    Args:
        attachments: The ``attachments`` block of the status result, or None
            when the result carries none (nothing is printed then).

    Returns:
        Whether the ``schema behind code`` note was printed, so a later section
        that finds the schema behind too does not print it a second time.
    """
    if not attachments:
        return False
    from osprey.imaging.formats import skip_reason_text

    output.report("")
    output.report("Attachments:")
    render_reason = attachments.get("render_unavailable")
    if render_reason:
        output.note(f"render: unavailable: {render_reason}")
    else:
        output.note(f"render: {attachments.get('render')}")
    size = attachments.get("bytes")
    output.note(f"stored bytes: {size if size is not None else 'unknown'}")
    if attachments.get("pending") is None or attachments.get("skipped") is None:
        output.note(_SCHEMA_BEHIND)
        return True
    output.note(f"pending: {attachments['pending']}")
    for code, count in sorted(attachments["skipped"].items()):
        if count:
            output.note(f"skipped {code}: {count}. Reason: {skip_reason_text(code)}.")
    return False


_CAPTION_KEY = "ariel.enhancement_modules.image_caption"
_CAPTION_ENHANCE = "osprey ariel enhance --module image_caption"


def _report_captions(captions: dict | None) -> None:
    """Print the caption lines of ``osprey ariel status`` that call for an action.

    Args:
        captions: The ``captions`` block of the status result, or None when no
            caption model is configured (nothing is printed then).
    """
    if not captions:
        return
    over_cap = captions.get("over_cap") or 0
    if over_cap:
        output.report(
            f"image_caption: {over_cap} pictures past {_CAPTION_KEY}.max_images_per_entry "
            f"have no caption. To caption them, raise the key, then run "
            f"{_CAPTION_ENHANCE} --retry-failed."
        )
    older = captions.get("older_prompt") or 0
    if older:
        output.report(
            f"image_caption: {older} captions made with an older prompt. To caption them "
            f"again with {_CAPTION_KEY}.prompt_template, run {_CAPTION_ENHANCE} --refresh-stale."
        )
    pending = captions.get("refresh_pending") or 0
    if pending:
        output.report(
            f"image_caption: {pending} captions are waiting to be made again with the "
            "current prompt; the next picture pass makes them."
        )
    failed = captions.get("refresh_failed") or 0
    if failed:
        output.report(
            f"image_caption: {failed} captions could not be made again and keep their old "
            f"text. After fixing {_CAPTION_KEY}.prompt_template or the model, run "
            f"{_CAPTION_ENHANCE} --refresh-stale."
        )
    unrecorded = captions.get("unrecorded_prompt") or 0
    if unrecorded:
        output.note(
            f"image_caption: {unrecorded} captions record no prompt; --refresh-stale "
            "leaves them as they are."
        )


def _report_stale_causes(name: str, stale: dict[str, int], command: str | None) -> None:
    """Print one line per stale cause of one text-embedding table.

    Args:
        name: The configured model name of the table.
        stale: Entry count per stale code, as ``classify_build_keys`` returns it.
        command: The command that rebuilds the table, appended to the last
            line so it prints once per table; None prints the causes alone.
    """
    from osprey.services.ariel_search.vocabulary.entry import CAUSE_PHRASES

    causes = [(code, stale[code]) for code in CAUSE_PHRASES if stale.get(code)]
    for index, (code, count) in enumerate(causes):
        line = f"text_embedding {name}: {count} entries embedded {CAUSE_PHRASES[code]}."
        if command is not None and index == len(causes) - 1:
            line += f" To rebuild them with the current settings, run {command}."
        output.report(line)


def _report_embedding_builds(result: dict, schema_note_printed: bool) -> None:
    """Print the text-embedding build lines of ``osprey ariel status`` that call for an action.

    Args:
        result: The status result; its ``embedding_tables`` elements carry the
            build verdict of each table.
        schema_note_printed: Whether an earlier section already printed the
            ``schema behind code`` note, which this one then leaves out.
    """
    # Aliased: ``reembed_command`` is this module's click command.
    from osprey.services.ariel_search.enhancement.status import (
        reembed_command as reembed_command_line,
    )

    for table in result.get("embedding_tables") or []:
        reason = table.get("verdict_unavailable")
        model = table.get("model") or {}
        name = str(model.get("name"))
        if reason == "schema":
            if not schema_note_printed:
                output.note(_SCHEMA_BEHIND)
                schema_note_printed = True
        elif reason == "vocabulary":
            total = sum((table.get("built_with") or {}).values())
            output.report(
                f"text_embedding {name}: cannot check how {total} entries were embedded: "
                "the vocabulary does not load. Run: osprey ariel vocab-check"
            )
        elif reason is None:
            command = reembed_command_line(name, model.get("dimension"))
            _report_stale_causes(name, table.get("stale") or {}, command)
        elif reason == "vocabulary_disabled":
            _report_stale_causes(name, table.get("stale") or {}, None)


#: How each local server is started, for the ``unreachable`` line of status.
_SERVER_START = {
    "llama-cpp": "start llama-server, see the picture-search guide",
    "ollama": "start Ollama with `ollama serve`",
}


def _redacted_base_url(url: object) -> str | None:
    """*url* with any credentials and query removed, or None when there is none."""
    from urllib.parse import urlsplit, urlunsplit

    if not isinstance(url, str) or not url.strip():
        return None
    parts = urlsplit(url.strip())
    host = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host, parts.path, "", "")) or None


def _module_route(config_dict: dict, name: str) -> tuple[str, str | None, str | None]:
    """``(provider, model_id, base_url)`` of a module, read from the ``ariel`` config."""
    block = (config_dict.get("enhancement_modules") or {}).get(name) or {}
    if not isinstance(block, dict):
        block = {}
    provider = block.get("provider")
    if isinstance(provider, dict):
        base_url = provider.get("base_url")
        provider = provider.get("name")
    else:
        base_url = block.get("base_url")
    if not provider:
        provider = (config_dict.get("embedding") or {}).get("provider")
    raw_model = block.get("model")
    model: dict = raw_model if isinstance(raw_model, dict) else {}
    model_id = model.get("model_id") or model.get("name")
    if not model_id and isinstance(block.get("models"), list) and block["models"]:
        first = block["models"][0]
        model_id = first.get("name") if isinstance(first, dict) else None
    if not base_url and provider:
        try:
            base_url = get_config_value(f"api.providers.{provider}.base_url", None)
        except Exception:
            base_url = None
    return str(provider or "its provider"), model_id, _redacted_base_url(base_url)


def module_skip_line(name: str, reason: str, config_dict: dict) -> str:
    """The one status line saying why module *name* is skipped.

    Args:
        name: Module name.
        reason: The module's ``health.reason``.
        config_dict: The ``ariel`` config section.

    Returns:
        ``<name>: skipped, <what is wrong> (<fix>, or set <key>.enabled: false)``.
    """
    provider, model_id, base_url = _module_route(config_dict, name)
    key = f"ariel.enhancement_modules.{name}"
    model = f"model {model_id}" if model_id else "the configured model"
    where = f" at {base_url}" if base_url else ""
    table = {
        "model": (
            f"{model} not available on {provider}",
            "pull it" if provider == "ollama" else f"set {key}.model to a model {provider} serves",
        ),
        "unreachable": (
            f"{provider} not reachable{where}",
            _SERVER_START.get(provider, f"start the {provider} server"),
        ),
        "auth": (
            f"{provider} refused the API key{where}",
            f"set the API key of api.providers.{provider}",
        ),
        "config": (
            "its configuration or the database schema is incomplete",
            f"check {key}, then run osprey ariel migrate",
        ),
        "no_reader": (
            f"{provider} cannot read pictures",
            "see the picture-search guide",
        ),
    }
    what, fix = table.get(reason, (f"unavailable ({reason})", f"check {key}"))
    return f"{name}: skipped, {what} ({fix}, or set {key}.enabled: false)"


def _report_module_health(modules: dict | None, config_dict: dict) -> None:
    """Print one line for every enabled module the status found unusable.

    Args:
        modules: The ``enhancement_modules`` block of the status result.
        config_dict: The ``ariel`` config section, for the model and server named.
    """
    for name, entry in sorted((modules or {}).items()):
        health = entry.get("health") if isinstance(entry, dict) else None
        if not isinstance(health, dict) or not entry.get("enabled"):
            continue
        reason = health.get("reason")
        if reason is None and health.get("reachable") is False:
            reason = "unreachable"
        if reason is not None:
            output.report(module_skip_line(name, reason, config_dict))


def _report_coverage(coverage: dict | None) -> None:
    """Print one line per enabled module: its entries in each badge-strip state.

    Args:
        coverage: The ``coverage`` block of the status result.
    """
    if not coverage:
        return
    output.report("Enhancement coverage:")
    for name, counts in coverage.items():
        output.note(
            f"- {counts.get('label') or name}: {counts['complete']} complete, "
            f"{counts.get('not_run', 0)} not run, "
            f"{counts['pending']} pending, {counts['stale']} stale, "
            f"{counts['failed']} failed, {counts['n/a']} n/a"
        )


def _fail_store_silent(e: StoreSilentError) -> NoReturn:
    """Print a store that did not answer in time as one failure line and exit 1.

    Every command reaches this one report through :class:`_ArielGroup`, so the
    words are the error's own and the same for each.

    Raises:
        SystemExit: Always, with code 1 and no chained traceback.
    """
    output.fail(
        str(e),
        None,
        "check that the ARIEL database is running and not overloaded; `osprey up` starts it",
    )
    raise SystemExit(1) from None


def _handle_db_error(e: Exception) -> None:
    """Raise SystemExit on a refused database connection, otherwise return.

    A store that did not answer is not guessed at here: it is a
    :class:`StoreSilentError`, which passes on to :func:`_fail_store_silent`.
    """
    from osprey.services.ariel_search.exceptions import StoreSilentError

    if isinstance(e, StoreSilentError):
        return
    msg = str(e)
    if "connection" in msg.lower() or "connect" in msg.lower():
        output.fail(
            "cannot connect to the ARIEL database",
            None,
            "start the database with `osprey up`",
        )
        raise SystemExit(1) from None


#: Registry-config attributes behind the three ARIEL choice options. The
#: attribute name is the whole parameter: the project registry's config and the
#: framework's baseline config carry the same three lists, so one name reaches
#: both the authoritative source and the fallback.
_SEARCH_MODULES_ATTR = "ariel_search_modules"
_ENHANCEMENT_MODULES_ATTR = "ariel_enhancement_modules"
_INGESTION_ADAPTERS_ATTR = "ariel_ingestion_adapters"


def _registered_names(attribute: str) -> tuple[str, ...]:
    """Return the names the registry knows about under *attribute*.

    The project registry is authoritative, so a deployment that registers its
    own search module, enhancement module or ingestion adapter gets it as a
    CLI choice without a code change. Building that registry needs a project
    ``config.yml``; when there is none (``--help`` run outside a project
    directory, say) the framework's own baseline registrations stand in.

    Which source answers is
    :func:`osprey.services.ariel_search.config.registered_ariel_names`'s call to
    make — one function owns that fallback, so ``osprey ariel status`` cannot
    report a module that ``--module`` refuses, and the refusal a config raises
    for a missing ``ariel.ingestion.adapter`` cannot advertise an adapter the
    CLI would reject. What this wrapper adds is the muting: probing the registry
    outside a project fails by design here, and a help screen is not the place
    to report a missing project config.

    Args:
        attribute: Registry-config list attribute, e.g. ``ariel_search_modules``.

    Returns:
        Registered names, in registry order.
    """
    import logging

    from osprey.services.ariel_search.config import registered_ariel_names

    muted = {name: logging.getLogger(name) for name in ("registry", "registry.loader")}
    previous_levels = {name: log.level for name, log in muted.items()}
    for log in muted.values():
        log.setLevel(logging.CRITICAL)
    try:
        return tuple(registered_ariel_names(attribute))
    finally:
        for name, log in muted.items():
            log.setLevel(previous_levels[name])


class _RegistryChoice(click.Choice):
    """Click choice type whose options come from the registry when parsed.

    ``click.Choice`` freezes its options when the decorator runs, which is
    import time — too early to reach the registry, since building one requires
    a project config. Resolving on attribute access defers the lookup to
    parsing and help rendering.
    """

    def __init__(self, attribute: str) -> None:
        """Build a choice type resolved from one registry-config attribute.

        Args:
            attribute: Registry-config list attribute the options come from.
        """
        self.attribute = attribute
        self.case_sensitive = True

    @property
    def choices(self) -> tuple[str, ...]:  # type: ignore[override]
        """Registered names, resolved on each access."""
        return _registered_names(self.attribute)


def _handle_missing_tables(e: Exception) -> None:
    """Raise SystemExit on missing-table errors, otherwise return."""
    msg = str(e)
    if "relation" in msg and "does not exist" in msg:
        output.fail(
            "the ARIEL database is not initialized",
            None,
            "run `osprey ariel migrate` to create the required tables",
        )
        raise SystemExit(1) from None


#: Remedy line printed under a :class:`ModuleConfigError`, keyed by the
#: error's ``key``. A key without an entry has no single fix worth naming, and
#: the failure line alone already names the offending setting.
_MODULE_CONFIG_REMEDIES: dict[str, str] = {
    "ariel.vocabulary.path": (
        "fix ariel.vocabulary.path or set ariel.vocabulary.expand_entries: false"
    ),
    "osprey ariel migrate": "osprey ariel migrate",
}


def _remedy_for(key: str) -> str | None:
    """Return the remedy line for a module-config refusal, or None when there is none.

    Args:
        key: The ``key`` of a :class:`ModuleConfigError` — a config key, or the
            command that repairs the refusal.

    Returns:
        The remedy text, or None for a key with no mapped remedy.
    """
    return _MODULE_CONFIG_REMEDIES.get(key)


def _fail_module_config(e: ModuleConfigError) -> NoReturn:
    """Print a module-config refusal as one failure line and exit 1.

    Args:
        e: The refusal; its message is the failure line and its ``key`` picks
            the remedy.

    Raises:
        SystemExit: Always, with code 1 and no chained traceback.
    """
    output.fail(str(e), None, _remedy_for(e.key))
    raise SystemExit(1) from None


def _qmd_resync_pre_step(config_dict: dict) -> None:
    """Bring the qmd markdown mirror up to date before ingesting.

    Entries written straight to Postgres never reach an enhancer, so without
    this pass their content would sit in the database unmirrored until the next
    time something happened to touch them. Runtime failures are reported and
    swallowed: ingestion's job is the database, and a mirror that cannot be
    written is not a reason to abandon it. A module-config refusal is not
    swallowed — the same configuration would refuse the ingest itself — so it
    ends the command with exit 1.

    Args:
        config_dict: Raw ``ariel`` config section.

    Raises:
        SystemExit: On a module-config refusal.
    """
    from osprey.services.ariel_search.cli_operations import resync_qmd_mirror_best_effort
    from osprey.services.ariel_search.exceptions import ModuleConfigError

    try:
        asyncio.run(
            resync_qmd_mirror_best_effort(
                config_dict, progress=output.report, store_deadline_s=_STORE_DEADLINE_S
            )
        )
    except ModuleConfigError as e:
        _fail_module_config(e)


# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------


def _anchor_project_config(ctx: click.Context) -> None:
    """Answer this command's config lookups from the deployment it is typed in.

    Every verb here reads its config through unqualified lookups, which know
    only ``CONFIG_FILE`` and a ``config.yml`` in the working directory. A
    deployment repo keeps its render at ``build/config.yml`` and its operator
    stands at the repo root or inside it, so the render is resolved the way
    every other host verb resolves it
    (:func:`osprey.cli.project_utils.resolve_config_path`) and anchored for
    the life of the command.

    No environment variable takes part: one naming another deployment must
    not change which deployment the command typed here acts on. With no config
    to find, nothing is anchored: a verb that needs none (``vocab-check PATH``,
    ``--help``) still runs, and one that needs one reports it missing.
    """
    from osprey_connectors.config import config_anchored_at

    from .project_utils import resolve_config_path

    config_path = Path(resolve_config_path())
    if config_path.is_file():
        ctx.with_resource(config_anchored_at(config_path))


class _ArielGroup(click.Group):
    """The ``ariel`` group: one report for a store that did not answer in time."""

    def invoke(self, ctx: click.Context) -> object:
        """Run the command; a silent store ends it with :func:`_fail_store_silent`."""
        from osprey.services.ariel_search.exceptions import StoreSilentError

        try:
            return super().invoke(ctx)
        except StoreSilentError as e:
            _fail_store_silent(e)


@click.group("ariel", cls=_ArielGroup)
@click.pass_context
def ariel_group(ctx: click.Context) -> None:
    """ARIEL search service commands.

    Commands for managing the ARIEL (Agentic Retrieval Interface for
    Electronic Logbooks) search service.
    """
    _anchor_project_config(ctx)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@ariel_group.command("status")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
def status_command(output_json: bool) -> None:
    """Show ARIEL service status.

    Displays database connection, embedding tables, and enhancement stats.
    """
    from osprey.services.ariel_search.cli_operations import get_status

    config_dict = _ariel_section()

    # Under ``--json`` the whole body runs in machine mode, so every renderer
    # line goes to stderr and stdout carries one document for a script to parse.
    with output.machine_mode() if output_json else nullcontext():
        result = asyncio.run(
            get_status(config_dict, config_dir=_config_dir(), store_deadline_s=_STORE_DEADLINE_S)
        )

        if output_json:
            _emit_json_document(result)
            return

        output.report(f"ARIEL Status: {result['status']}")
        output.note(result["message"])
        for error in result.get("errors") or []:
            output.report(error)

        # Outside the guard below on purpose: the vocabulary is read from the
        # config file, so its line is exactly as true with the database down as
        # with it up, and that is when an operator most needs to read it.
        _report_vocabulary(result.get("vocabulary"))

        if result["status"] != "error":
            output.report("")
            output.section(
                "",
                {
                    "Database": result["database"]["uri"],
                    "Total entries": result["entries"],
                    "Last ingestion": result.get("last_ingestion") or "never",
                },
            )
            output.report("")
            output.report("Embedding tables:")
            for table in result.get("embedding_tables", []):
                active = " (active)" if table["active"] else ""
                output.note(f"- {table['table']}: {table['entries']} entries{active}")
            image_tables = result.get("image_embedding_tables") or []
            if image_tables:
                output.report("Image embedding tables:")
                for table in image_tables:
                    active = " (active)" if table["active"] else ""
                    output.note(f"- {table['table']}: {table['pictures']} pictures{active}")

            # Printed only when there is something to clean up: these are rows
            # in the store that no registered module writes any more, and this
            # is the surface an operator already reads.
            orphaned = result.get("orphaned_enhancement_modules") or {}
            if orphaned:
                leftovers = ", ".join(
                    f"{name} ({counts['complete']} complete, {counts['failed']} failed, "
                    f"{counts['pending']} pending)"
                    for name, counts in sorted(orphaned.items())
                )
                output.report(f"Rows from unregistered enhancement modules: {leftovers}")

            _report_coverage(result.get("coverage"))
            _report_module_health(result.get("enhancement_modules"), config_dict)

            schema_note_printed = _report_attachments(result.get("attachments"))
            _report_captions(result.get("captions"))
            _report_embedding_builds(result, schema_note_printed)


@ariel_group.command("migrate")
def migrate_command() -> None:
    """Run ARIEL database migrations.

    Creates required database schema and tables based on enabled modules.
    """
    from osprey.services.ariel_search.cli_operations import run_migrate

    config_dict = _load_ariel_config()
    try:
        busy = asyncio.run(
            run_migrate(config_dict, progress=output.report, store_deadline_s=_STORE_DEADLINE_S)
        )
    except Exception as e:
        _handle_db_error(e)
        raise
    for name in busy or []:
        output.report(f"{name}: tables busy, not applied. Run `osprey ariel migrate` again.")
    if busy:
        raise SystemExit(1)


def _sync_watch_forever(config_dict: dict) -> None:
    """Run the sync-then-watch daemon and translate how it ended into an exit code.

    Stopping on the scheduler's consecutive-failure cap is a failure the
    supervisor running this process must see; a signal and the cancellation it
    causes are an ordinary shutdown.
    """
    from osprey.services.ariel_search.cli_operations import run_sync_watch
    from osprey.services.ariel_search.ingestion.scheduler import StopReason

    try:
        reason = asyncio.run(
            run_sync_watch(config_dict, progress=output.report, store_deadline_s=_STORE_DEADLINE_S)
        )
    except (asyncio.CancelledError, KeyboardInterrupt):
        reason = StopReason.SIGNAL

    if reason is StopReason.FAILURE_CAP:
        output.fail("Watch stopped: too many consecutive ingestion failures.")
        raise SystemExit(1)

    output.report("")
    output.report("Stopping the watcher.")


@ariel_group.command("sync")
@click.option("--limit", type=int, help="Maximum entries to ingest per run")
@click.option("--watch", is_flag=True, help="Keep polling the source after the sync.")
def sync_command(limit: int | None, watch: bool) -> None:
    """Sync ARIEL database: migrate, incremental ingest, enhance.

    Idempotent — safe to run on every build. Only fetches new entries
    since the last successful ingest run. On a fresh database, runs
    a full ingest.

    With --watch the process stays up and keeps polling after the sync, and a
    sync that fails is logged rather than fatal: the first poll that reaches the
    source does the full ingest. --limit applies to the one-shot sync only.

    Example:
        osprey ariel sync                # Full sync
        osprey ariel sync --limit 1000   # Limit ingest to 1000 entries
        osprey ariel sync --watch        # Sync, then keep polling
    """
    from osprey.services.ariel_search.cli_operations import run_sync
    from osprey.services.ariel_search.exceptions import DatabaseQueryError, ModuleConfigError

    config_dict = _load_ariel_config()
    try:
        if watch:
            # The failure cap leaves through SystemExit, which is a
            # BaseException and so passes both handlers below untranslated.
            _sync_watch_forever(config_dict)
            return

        result = asyncio.run(
            run_sync(
                config_dict, limit=limit, progress=output.report, store_deadline_s=_STORE_DEADLINE_S
            )
        )
        output.report("")
        output.report(
            f"Sync complete: "
            f"{result.entries_ingested} ingested, "
            f"{result.entries_enhanced} enhanced, "
            f"{result.entries_failed} failed"
        )
        if result.migrations_applied:
            output.note(f"Migrations applied: {result.migrations_applied}")
    except ModuleConfigError as e:
        _fail_module_config(e)
    except DatabaseQueryError as e:
        _handle_missing_tables(e)
        raise
    except Exception as e:
        _handle_db_error(e)
        raise


def _warn_unreadable(count: int) -> None:
    """Warn about the entries an ingest pass skipped because it could not read them."""
    if count:
        output.warn(
            f"Skipped {count} entries that could not be read",
            "The ingest log names each one.",
        )


@ariel_group.command("ingest")
@click.option("--source", "-s", required=True, help="Source file path or URL")
@click.option(
    "--adapter",
    "-a",
    type=_RegistryChoice(_INGESTION_ADAPTERS_ATTR),
    default=None,
    help="Adapter type (overrides config)",
)
@click.option(
    "--since", type=click.DateTime(), help="Only ingest entries after this date (facility time)"
)
@click.option("--limit", type=int, help="Maximum entries to ingest")
@click.option("--dry-run", is_flag=True, help="Parse entries without storing")
def ingest_command(
    source: str,
    adapter: str | None,
    since: datetime | None,
    limit: int | None,
    dry_run: bool,
) -> None:
    """Ingest logbook entries from a source file or URL.

    Parses entries from the source using the specified adapter
    and stores them in the ARIEL database. Accepts both local
    file paths and HTTP/HTTPS URLs.
    """
    from osprey.services.ariel_search.cli_operations import run_ingest
    from osprey.services.ariel_search.exceptions import DatabaseQueryError, ModuleConfigError

    config_dict = _load_ariel_config()
    _qmd_resync_pre_step(config_dict)
    try:
        result = asyncio.run(
            run_ingest(
                config_dict,
                source,
                adapter,
                since,
                limit,
                dry_run,
                progress=output.report,
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
        output.report("")
        if result.dry_run:
            output.report(f"Dry run complete: {result.count} entries would be ingested")
            _warn_unreadable(result.unreadable_count)
            if result.enhancer_names:
                output.note(f"Enhancement modules would run: {result.enhancer_names}")
        else:
            output.report(f"Ingestion complete: {result.count} entries stored")
            _warn_unreadable(result.unreadable_count)
            if result.enhancer_names:
                output.note(f"Enhancement complete: {result.enhanced_count} enhancements applied")
    except ModuleConfigError as e:
        _fail_module_config(e)
    except DatabaseQueryError as e:
        _handle_missing_tables(e)
        raise
    except Exception as e:
        _handle_db_error(e)
        raise


@ariel_group.group("attachments")
def attachments_group() -> None:
    """Attachment copy commands."""


def _backfill_project_config() -> dict:
    """Return the top-level keys the backfill hint names, read without probing anything."""
    keys = ("container_runtime", "project_name", "project_root")
    found: dict = {}
    for key in keys:
        try:
            value = get_config_value(key, None)
        except Exception:
            value = None
        if isinstance(value, (str, Path)) and str(value):
            found[key] = str(value)
    return found


def _report_counts(title: str, counts: dict) -> None:
    """Print one dry-run counter: its total, then one line per declared type and host."""
    total = sum(counts.values())
    output.report(f"{title}: {total}")
    for (mime, host), n in sorted(counts.items()):
        output.note(f"{mime} from {host}: {n}")


def _report_backfill_plan(result: BackfillResult) -> None:
    """Print the dry-run and probe sections of a backfill result."""
    plan = result.plan
    if plan is None:
        return
    output.report(f"Dry run: {plan.entries} entries examined, nothing written")
    _report_counts("no row yet", plan.no_row)
    _report_counts("pending", plan.pending)
    for code, counts in sorted(plan.skipped.items()):
        _report_counts(f"skipped {code}", counts)
    _report_counts("would fetch", plan.would_fetch)
    _report_counts("per_entry_limit (not fetched)", plan.per_entry_limit)
    for code, counts in sorted(plan.still_skipped.items()):
        _report_counts(f"stays skipped {code}", counts)
    _report_counts("not fetchable from this source", plan.not_fetchable)
    _report_counts("would render (no network)", plan.would_render)
    probe = result.probe
    if probe is not None:
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(probe.outcomes.items())) or "none"
        output.report(
            f"Probe: {probe.sampled} HEAD requests ({outcomes}); estimate: "
            f"~{probe.estimate} of {sum(plan.would_fetch.values())} would copy"
        )


@attachments_group.command("backfill")
@click.option("--limit", type=int, help="Maximum entries to visit")
@click.option("--dry-run", is_flag=True, help="Count what would be fetched; no network, no writes")
@click.option(
    "--probe",
    type=click.IntRange(min=1),
    default=None,
    help="HEAD this many sampled pictures and print an estimate (implies --dry-run)",
)
@click.option("--wait", is_flag=True, help="Wait for a copy running in another process")
@click.option(
    "--retry-decoder-failed",
    "retry_decoder_failed",
    is_flag=True,
    help="Render again the stored pictures the decoder could not read",
)
def backfill_command(
    limit: int | None, dry_run: bool, probe: int | None, wait: bool, retry_decoder_failed: bool
) -> None:
    """Record and copy the pictures of every stored entry, newest first.

    Recovers entries ingested before the upgrade, under copy_on_ingest none, or
    whose record step failed; retries config- and source-skipped pictures and
    renders stored originals that have no rendition. --retry-decoder-failed
    also renders again the stored pictures the decoder could not read.
    """
    from osprey.services.ariel_search.cli_operations import backfill_exec_line, run_backfill
    from osprey.services.ariel_search.exceptions import DatabaseQueryError

    args: list[str] = []
    if limit is not None:
        args += ["--limit", str(limit)]
    if dry_run:
        args.append("--dry-run")
    if probe is not None:
        args += ["--probe", str(probe)]
    if wait:
        args.append("--wait")
    if retry_decoder_failed:
        args.append("--retry-decoder-failed")

    config_dict = _load_ariel_config()
    try:
        result = asyncio.run(
            run_backfill(
                config_dict,
                limit=limit,
                dry_run=dry_run,
                probe=probe,
                wait=wait,
                retry_decoder_failed=retry_decoder_failed,
                progress=output.report,
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
    except DatabaseQueryError as e:
        _handle_missing_tables(e)
        raise
    except Exception as e:
        _handle_db_error(e)
        raise

    output.report(f"Run in the deployment: {backfill_exec_line(_backfill_project_config(), args)}")
    output.note(f"proxy: {result.proxy or 'none (direct)'}")
    output.note(f"CA: {result.ca_bundle or 'image trust store'}")

    if result.status == "no_copy_state":
        output.fail(
            "the attachment copy state is missing",
            None,
            "run osprey ariel migrate first",
        )
        raise SystemExit(1)
    if result.status == "locked":
        output.report("copy: running in another process (use --wait to wait for it)")
        return
    if result.dry_run:
        _report_backfill_plan(result)
        return
    skipped = ", ".join(f"{k} {v}" for k, v in sorted(result.skipped.items())) or "none"
    output.report(
        f"Backfill complete: {result.entries} entries, {result.fetches} fetches, "
        f"{result.copied} copied, {result.rendered} rendered, {result.pending} pending, "
        f"skipped: {skipped}"
    )
    if retry_decoder_failed:
        output.report(f"Decoder failures reset for a re-render: {result.decoder_reset}")
    if result.record_failed or result.copy_failed:
        output.warn(
            f"{result.record_failed} entries not recorded, {result.copy_failed} copies failed",
            "The ARIEL log names each one; run backfill again to retry them.",
        )
        raise SystemExit(1)


@ariel_group.command("watch")
@click.option("--source", "-s", help="Source file path or URL (overrides config)")
@click.option(
    "--adapter",
    "-a",
    type=_RegistryChoice(_INGESTION_ADAPTERS_ATTR),
    help="Adapter type (overrides config)",
)
@click.option("--once", is_flag=True, help="Run a single poll cycle and exit")
@click.option("--interval", type=int, help="Override poll interval (seconds)")
@click.option("--dry-run", is_flag=True, help="Show what would be ingested without storing")
def watch_command(
    source: str | None,
    adapter: str | None,
    once: bool,
    interval: int | None,
    dry_run: bool,
) -> None:
    """Watch a source for new logbook entries.

    Continuously polls the configured source for new entries and
    ingests them into the ARIEL database. Uses the last successful
    ingestion timestamp to fetch only new entries.

    Requires at least one prior ingest by default: 'osprey ariel sync', or
    'osprey ariel ingest --source <file|URL>'.
    Use --once for a single poll cycle.

    Example:
        osprey ariel watch                         # Watch using config
        osprey ariel watch --once --dry-run        # Preview one cycle
        osprey ariel watch --interval 300          # Poll every 5 minutes
        osprey ariel watch -s https://api/logbook  # Override source URL
    """
    from osprey.services.ariel_search.cli_operations import run_watch
    from osprey.services.ariel_search.exceptions import DatabaseQueryError, ModuleConfigError

    config_dict = _load_ariel_config()
    # Covers the single --once cycle; in daemon mode run_watch repeats this
    # pre-step at the head of every poll the scheduler makes.
    _qmd_resync_pre_step(config_dict)
    try:
        result = asyncio.run(
            run_watch(
                config_dict,
                source,
                adapter,
                once,
                interval,
                dry_run,
                progress=output.report,
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
        if result is not None:
            prefix = "[dry-run] " if result.dry_run else ""
            output.report("")
            output.report(
                f"{prefix}Poll complete: "
                f"{result.entries_added} added, "
                f"{result.entries_updated} updated, "
                f"{result.entries_failed} failed "
                f"({result.duration_seconds:.1f}s)"
            )
            if result.since:
                output.note(f"Since: {result.since.isoformat()}")
    except ModuleConfigError as e:
        _fail_module_config(e)
    except ValueError as e:
        output.fail(str(e))
        raise SystemExit(1) from None
    except DatabaseQueryError as e:
        _handle_missing_tables(e)
        raise
    except KeyboardInterrupt:
        output.report("")
        output.report("Stopping the watcher.")
    except Exception as e:
        _handle_db_error(e)
        raise


@ariel_group.command("enhance")
@click.option(
    "--module",
    "-m",
    type=_RegistryChoice(_ENHANCEMENT_MODULES_ATTR),
    help="Enhancement module to run",
)
@click.option("--force", is_flag=True, help="Re-process already enhanced entries")
@click.option("--limit", type=int, default=100, help="Maximum entries to process")
@click.option(
    "--retry-failed",
    is_flag=True,
    help="With --module, retry the entries (and pictures) that module gave up on",
)
@click.option(
    "--refresh-stale",
    is_flag=True,
    help="With --module image_caption, caption again the pictures captioned with an older prompt",
)
@click.option(
    "--entry",
    "entry_id",
    default=None,
    help="With --module, re-run that module for this one entry when it is failed or stale",
)
@click.pass_context
def enhance_command(
    ctx: click.Context,
    module: str | None,
    force: bool,
    limit: int,
    retry_failed: bool,
    refresh_stale: bool,
    entry_id: str | None,
) -> None:
    """Run enhancement modules on entries.

    Processes entries that haven't been enhanced yet, or re-processes the
    newest entries with the text modules if --force is specified. Picture
    modules keep their results per picture and model, so --force never
    re-runs them; --retry-failed gives a module's failures a new try, and
    --refresh-stale captions again what an older caption prompt produced.
    --entry re-runs one module for one failed or stale entry, the command an
    entry's enhancement card shows.
    """
    from osprey.services.ariel_search.cli_operations import (
        ENTRY_NEEDS_MODULE,
        FORCE_REFUSAL,
        EntryRerunRefused,
        _runs_in_catchup,
        run_enhance,
    )
    from osprey.services.ariel_search.exceptions import ModuleConfigError

    if entry_id is not None:
        if not module:
            output.fail(ENTRY_NEEDS_MODULE)
            raise SystemExit(1)
        explicit_limit = ctx.get_parameter_source("limit") not in (
            None,
            click.core.ParameterSource.DEFAULT,
        )
        clashing = [
            flag
            for flag, given in (
                ("--force", force),
                ("--limit", explicit_limit),
                ("--retry-failed", retry_failed),
                ("--refresh-stale", refresh_stale),
            )
            if given
        ]
        if clashing:
            output.fail(f"--entry runs one entry and cannot be combined with {', '.join(clashing)}")
            raise SystemExit(1)
    if force and module and _runs_in_catchup(module):
        output.fail(FORCE_REFUSAL)
        raise SystemExit(1)
    if retry_failed and not module:
        output.fail("--retry-failed needs --module: name the module whose failures to retry")
        raise SystemExit(1)
    if refresh_stale and module != "image_caption":
        output.fail("--refresh-stale needs --module image_caption")
        raise SystemExit(1)

    config_dict = _load_ariel_config()
    try:
        asyncio.run(
            run_enhance(
                config_dict,
                module,
                force,
                limit,
                progress=output.report,
                retry_failed=retry_failed,
                refresh_stale=refresh_stale,
                entry_id=entry_id,
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
    except ModuleConfigError as e:
        _fail_module_config(e)
    except EntryRerunRefused as e:
        output.fail(str(e))
        raise SystemExit(1) from None


@ariel_group.command("models")
def models_command() -> None:
    """List embedding models and their tables.

    Shows all embedding tables in the database and their status.
    """
    from osprey.services.ariel_search.cli_operations import list_models

    config_dict = _load_ariel_config()
    tables = asyncio.run(list_models(config_dict, store_deadline_s=_STORE_DEADLINE_S))

    if not tables:
        output.report("No embedding tables found.")
        return

    output.report("Embedding models:")
    for table in tables:
        active = " (active)" if table["is_active"] else ""
        items: dict[str, object] = {"Entries": table["entry_count"]}
        if table["dimension"]:
            items["Dimension"] = table["dimension"]
        output.report("")
        output.section(f"{table['table_name']}{active}", items)


@ariel_group.command("search")
@click.argument("query")
@click.option(
    "--mode",
    type=_RegistryChoice(_SEARCH_MODULES_ATTR),
    default=None,
    help="Search module to use. Defaults to ariel.default_search_mode.",
)
@click.option("--limit", type=int, default=10, help="Maximum results")
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
def search_command(query: str, mode: str | None, limit: int, output_json: bool) -> None:
    """Search the logbook.

    Execute a search query using the ARIEL agent.
    """
    from osprey.services.ariel_search.cli_operations import run_search

    config_dict = _ariel_section()

    # Under ``--json`` the whole body runs in machine mode, so every renderer
    # line goes to stderr and stdout carries one document for a script to parse.
    with output.machine_mode() if output_json else nullcontext():
        result = asyncio.run(
            run_search(config_dict, query, mode, limit, store_deadline_s=_STORE_DEADLINE_S)
        )

        if output_json:
            _emit_json_document(result)
            return

        if result.get("error"):
            output.fail(str(result["error"]))
            return

        output.report(f"Query: {result['query']}")
        output.report(f"Modes: {', '.join(result['search_modes']) or 'none'}")
        output.report("")

        if result["answer"]:
            output.report(result["answer"])
            if result["sources"]:
                output.report("")
                output.report(f"Sources: {', '.join(result['sources'])}")
        elif result.get("entries"):
            # Direct (non-RAG) modes return entries without a composed answer.
            for idx, entry in enumerate(result["entries"], 1):
                timestamp = entry.get("timestamp", "")[:16].replace("T", " ")
                header = f"{idx}. [{entry.get('entry_id', '?')}] {entry.get('title', '')}"
                output.report(header)
                byline = "   ".join(part for part in (timestamp, entry.get("author", "")) if part)
                if byline:
                    output.note(byline)
        else:
            output.report("No results found.")


@ariel_group.command("reembed")
@click.option("--model", required=True, help="Embedding model name (e.g., nomic-embed-text)")
@click.option("--dimension", type=int, required=True, help="Embedding dimension (e.g., 768)")
@click.option("--batch-size", type=int, default=100, help="Entries per batch")
@click.option("--dry-run", is_flag=True, help="Show what would be done without executing")
@click.option("--force", is_flag=True, help="Overwrite existing embeddings")
def reembed_command(
    model: str,
    dimension: int,
    batch_size: int,
    dry_run: bool,
    force: bool,
) -> None:
    """Re-embed entries with a new or existing model.

    Creates embeddings for all entries using the specified model.
    If the model's embedding table doesn't exist, it will be created.

    Example:
        osprey ariel reembed --model nomic-embed-text --dimension 768
        osprey ariel reembed --model mxbai-embed-large --dimension 1024 --force
    """
    from osprey.services.ariel_search.cli_operations import run_reembed
    from osprey.services.ariel_search.exceptions import ModuleConfigError

    config_dict = _load_ariel_config()
    try:
        result = asyncio.run(
            run_reembed(
                config_dict,
                model,
                dimension,
                batch_size,
                dry_run,
                force,
                progress=output.report,
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
    except ModuleConfigError as e:
        _fail_module_config(e)
    if not result.dry_run:
        output.report("")
        output.section(
            "Re-embedding complete:",
            {
                "Processed": result.processed,
                "Skipped (existing)": result.skipped,
                "Errors": result.errors,
            },
        )


@ariel_group.command("quickstart")
@click.option(
    "--source",
    "-s",
    type=click.Path(exists=True),
    help="Custom logbook JSON file (default: use config or bundled demo data)",
)
def quickstart_command(source: str | None) -> None:
    """Quick setup for ARIEL logbook search.

    \b
    Runs the complete setup sequence:
    1. Checks database connection (prompts to run 'osprey up' if down)
    2. Runs database migrations
    3. Ingests the configured logbook source (or the --source file)
    4. Enhances: the enabled inline modules on each entry as it is
       ingested; with no ingestion source, every enabled module over
       the entries the logbook already holds

    \b
    Example:
        osprey ariel quickstart                    # Use the configured source
        osprey ariel quickstart -s my_logbook.json # Use custom data
    """
    from osprey.services.ariel_search.cli_operations import run_quickstart
    from osprey.services.ariel_search.exceptions import ModuleConfigError

    config_dict = _load_ariel_config()
    try:
        asyncio.run(
            run_quickstart(
                config_dict,
                source,
                progress=output.report,
                project_dir=_config_dir(),
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
    except ModuleConfigError as e:
        _fail_module_config(e)
    except Exception as e:
        _handle_db_error(e)
        raise


ariel_group.add_command(retired_web_command("ariel", "ARIEL"))


@ariel_group.command("purge")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
@click.option("--embeddings-only", is_flag=True, help="Only purge embedding tables, keep entries")
def purge_command(yes: bool, embeddings_only: bool) -> None:
    """Purge all ARIEL data from the database.

    WARNING: This permanently deletes all logbook entries and embeddings!
    Use --embeddings-only to keep entries but clear embedding tables.

    Example:
        osprey ariel purge              # Interactive confirmation
        osprey ariel purge -y           # Skip confirmation
        osprey ariel purge --embeddings-only  # Keep entries, clear embeddings
    """
    from osprey.services.ariel_search.cli_operations import execute_purge, get_purge_info

    config_dict = _load_ariel_config()

    try:
        info = asyncio.run(get_purge_info(config_dict, store_deadline_s=_STORE_DEADLINE_S))
    except Exception as e:
        _handle_db_error(e)
        raise

    if embeddings_only:
        detail = (
            f"embedding tables: {info.embedding_tables or '(none)'}\n"
            f"image embedding tables: {info.image_embedding_tables or '(none)'}\n"
            f"the {info.entry_count} logbook entries are kept"
        )
    else:
        detail = (
            f"all {info.entry_count} logbook entries\n"
            f"all embedding tables: {info.embedding_tables or '(none)'}\n"
            f"all image embedding tables: {info.image_embedding_tables or '(none)'}\n"
            "all ingestion history"
        )
    output.warn("this deletes ARIEL data for good", detail)

    if not yes and not click.confirm("\nAre you sure you want to continue?"):
        output.report("Nothing was deleted.")
        return

    try:
        asyncio.run(
            execute_purge(
                config_dict,
                embeddings_only,
                progress=output.report,
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
    except Exception as e:
        _handle_db_error(e)
        raise


@ariel_group.command("qmd-resync")
@click.option("--rebuild", is_flag=True, help="Wipe the mirror and re-export every entry")
def qmd_resync_command(rebuild: bool) -> None:
    """Re-export logbook entries the markdown mirror never saw.

    The qmd sidecar searches a markdown mirror of the logbook, and that mirror
    is normally written by the qmd_export enhancement module as entries are
    ingested. Three mutation paths write straight to the database and never
    reach an enhancer, so their content would otherwise never be searchable:

    \b
      - creating a local entry in the ARIEL web interface
      - re-upserting an entry when an attachment is uploaded
      - entry_create upserts from the logbook write service

    This command finds every entry changed since the last run and re-exports
    it. Entries whose content is unchanged are left alone, so a run that finds
    only bookkeeping updates writes nothing and costs the sidecar nothing.

    Ingest and watch already run this pass before their own work, so a routine
    deployment never needs to run it by hand. Reach for --rebuild after
    'osprey ariel purge' or any other wholesale change: it is the only pass
    that clears mirrored files for entries that no longer exist.

    \b
    Example:
        osprey ariel qmd-resync              # Catch up on recent changes
        osprey ariel qmd-resync --rebuild    # Rebuild the mirror from scratch
    """
    from osprey.services.ariel_search.cli_operations import run_qmd_resync
    from osprey.services.ariel_search.exceptions import ModuleConfigError

    config_dict = _load_ariel_config()
    try:
        result = asyncio.run(
            run_qmd_resync(
                config_dict,
                rebuild=rebuild,
                progress=output.report,
                store_deadline_s=_STORE_DEADLINE_S,
            )
        )
    except ModuleConfigError as e:
        _fail_module_config(e)
    except ValueError as e:
        output.fail(
            "the qmd markdown mirror has nowhere to write",
            str(e),
            "set ariel.enhancement_modules.qmd_export.settings.mirror_path "
            "under `config:` in profile.yml",
        )
        raise SystemExit(1) from None
    except Exception as e:
        _handle_db_error(e)
        _handle_missing_tables(e)
        raise

    if result is None:
        output.report("The qmd_export enhancement module is not enabled; nothing to resync")
        return

    rows: list[tuple[str, object]] = []
    if result.rebuild:
        rows.append(("Removed before rebuild", result.removed))
    rows.extend(
        [
            ("Scanned", result.scanned),
            ("Written", result.written),
            ("Unchanged", result.unchanged),
        ]
    )
    if result.failed:
        rows.append(("Failed", result.failed))
    rows.append(("Expansion key", result.expansion_key or "none"))

    output.report("")
    output.section(f"Mirror: {result.mirror_path}", rows)


@ariel_group.command("vocab-check")
@click.argument("path", required=False, type=click.Path(path_type=Path))
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
def vocab_check_command(path: Path | None, output_json: bool) -> None:
    """Validate a facility vocabulary file.

    A vocabulary file lists the shorthand operators type beside the words the
    logbook actually uses, so that a search for 't/s' also finds
    'troubleshoot'. This command reads one and reports every problem in it, so
    a broken file is found at build time rather than by a search that quietly
    stops expanding.

    Checks the file named by PATH. With no PATH it checks the file named by
    ariel.vocabulary.path in config.yml — resolved relative to that config
    file, exactly as the web panel and the MCP server resolve it. No database
    is needed either way.

    \b
    Exit codes:
        0  the file is valid; warnings, if any, are printed
        1  the file has errors, all of which are listed

    Warnings never fail the check. They report the things that are legal but
    worth knowing: a form bound to more than one concept (it expands to every
    one of them), a form that can never match because a longer one always wins,
    and a word PostgreSQL's English text search discards.

    \b
    Example:
        osprey ariel vocab-check                     # the configured file
        osprey ariel vocab-check facility/ariel/vocabulary.yml
        osprey ariel vocab-check --json              # one JSON document
    """
    from osprey.services.ariel_search.cli_operations import check_vocabulary

    try:
        config_dict = _ariel_section()
    except FileNotFoundError:
        # An explicit PATH needs no project config at all; only the
        # "check the configured file" form depends on one being reachable.
        if path is None:
            raise
        config_dict = {}

    # Under ``--json`` the whole body runs in machine mode, so every renderer
    # line goes to stderr and stdout carries one document for a script to parse.
    with output.machine_mode() if output_json else nullcontext():
        result = check_vocabulary(
            config_dict,
            str(path) if path is not None else None,
            config_dir=_config_dir(),
        )

        if output_json:
            _emit_json_document(result)
            if result["status"] != "ok":
                raise SystemExit(1)
            return

        if result["status"] == "error":
            output.fail("no vocabulary file to check", result["message"])
            raise SystemExit(1)

        for warning in result["warnings"]:
            output.warn(warning)

        if result["errors"]:
            where = f": {result['path']}" if result["path"] else ""
            output.fail(
                f"vocabulary file has {len(result['errors'])} error(s){where}",
                "\n".join(result["errors"]),
                "fix every problem listed above, then run this check again",
            )
            raise SystemExit(1)

        output.report(f"Vocabulary OK: {result['concepts']} concepts ({result['path']})")


__all__ = ["ariel_group"]
