"""ALS Logbook ingestion adapter.

This module provides the adapter for ALS eLog system.
Supports both file-based (JSONL) and HTTP-based sources, and writing
to the ALS olog RPC API. Entry text is stored as plain text.
"""

import asyncio
import html
import json
import re
import ssl
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import unquote

import aiohttp

from osprey.services.ariel_search.attachments import fetchable_url, guess_mime_type
from osprey.services.ariel_search.exceptions import (
    AuthenticationRequiredError,
    IngestionError,
)
from osprey.services.ariel_search.ingestion.base import FacilityAdapter, parse_entry_time
from osprey.services.ariel_search.models import AttachmentInfo, EnhancedLogbookEntry
from osprey_connectors.logger import get_logger

if TYPE_CHECKING:
    from osprey.services.ariel_search.config import ARIELConfig, Origin
    from osprey.services.ariel_search.models import FacilityEntryCreateRequest

logger = get_logger("ariel")

# Default start date for full ALS logbook history
ALS_LOGBOOK_START_DATE = datetime(2003, 1, 1, tzinfo=UTC)

#: The shortest window the adapter still splits. A window no longer than this
#: that the source cannot answer, while it answers the window beside it, is
#: skipped and recorded in ``unreadable_ranges``.
MIN_WINDOW_SECONDS = 60


class WindowUnanswered(IngestionError):
    """The source gave no answer for one time window after every retry."""


#: The ``source_system`` value every row from this adapter carries.
ALS_SOURCE_SYSTEM = "ALS eLog"

# Tags the cleaner converts; any other ``<`` is ordinary text.
_LINE_TAGS = frozenset(
    {
        "div",
        "li",
        "ul",
        "ol",
        "tr",
        "table",
        "pre",
        "blockquote",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "html",
        "body",
        "center",
    }
)
_PARAGRAPH_TAGS = frozenset({"p"})
_BREAK_TAGS = frozenset({"br", "hr"})
_CELL_TAGS = frozenset({"td", "th"})
_DROP_CONTENT_TAGS = frozenset({"script", "style"})
_INLINE_TAGS = frozenset(
    {
        "span",
        "b",
        "i",
        "u",
        "em",
        "strong",
        "font",
        "sub",
        "sup",
        "s",
        "strike",
        "small",
        "big",
        "code",
        "tt",
        "tbody",
        "thead",
        "img",
        "a",
    }
)
_KNOWN_TAGS = (
    _LINE_TAGS | _PARAGRAPH_TAGS | _BREAK_TAGS | _CELL_TAGS | _DROP_CONTENT_TAGS | _INLINE_TAGS
)
_TAG = re.compile(
    r"<!--.*?-->|<(/?)("
    + "|".join(sorted(_KNOWN_TAGS, key=len, reverse=True))
    + r")\b((?:[^>\"']|\"[^\"]*\"|'[^']*')*)>",
    re.IGNORECASE | re.DOTALL,
)
_CDATA = re.compile(r"<!\[CDATA\[(.*?)\]\]>", re.DOTALL)
_HREF = re.compile(r"""href\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", re.IGNORECASE)
_TRAILING_SPACE = re.compile(r"[ \t]+\n")
_BLANK_RUN = re.compile(r"\n{3,}")
_MAX_DECODE_PASSES = 3
_ECHOED_PASSWORD = re.compile(r"<password\b[^>]*>.*?(?:</password>|$)", re.IGNORECASE | re.DOTALL)
# The logbook's escaping: a backslash run before a quote mark, or a doubled backslash.
_BACKSLASH_ESCAPE = re.compile(r"""\\+(['"])|\\{2,}""")


def _unescape_backslashes(match: re.Match[str]) -> str:
    """Return the quote mark an escape run guards, or else one backslash."""
    return match.group(1) or "\\"


def _end_with_newlines(out: list[str], newlines: int) -> None:
    """Append newlines until ``out`` ends in ``newlines`` of them; no-op while it is blank."""
    joined = "".join(out)
    if not joined.strip():
        return
    have = len(joined) - len(joined.rstrip("\n"))
    out.append("\n" * max(0, newlines - have))


def _markup_to_text(markup: str) -> str:
    """Convert allow-listed HTML tags in decoded text to plain-text layout.

    Text between tags is kept as is. Line breaks, paragraphs, line blocks and
    list items become newlines (``- `` before each item), a link becomes its
    text followed by `` (href)`` unless the two are equal, script and style
    content is dropped, comments and inline tags are removed.
    """
    out: list[str] = []
    links: list[tuple[str | None, int]] = []
    drop = 0
    pos = 0
    for match in _TAG.finditer(markup):
        if not drop:
            out.append(markup[pos : match.start()])
        pos = match.end()
        if match.group(2) is None:
            continue
        closing = match.group(1) == "/"
        tag = match.group(2).lower()
        attrs = match.group(3) or ""
        if tag in _DROP_CONTENT_TAGS:
            drop = max(0, drop - 1) if closing else drop + 1
        elif drop:
            continue
        elif tag in _BREAK_TAGS:
            out.append("\n")
        elif tag in _PARAGRAPH_TAGS:
            _end_with_newlines(out, 2)
        elif tag in _LINE_TAGS:
            _end_with_newlines(out, 1)
            if tag == "li" and not closing:
                out.append("- ")
        elif tag in _CELL_TAGS:
            if closing:
                out.append(" ")
        elif tag == "a":
            if not closing:
                found = _HREF.search(attrs)
                href = next((g for g in found.groups() if g is not None), None) if found else None
                links.append((html.unescape(href) if href else None, len(out)))
            elif links:
                href, start = links.pop()
                text = "".join(out[start:]).strip()
                if href and href != text:
                    out.append(f" ({href})")
    if not drop:
        out.append(markup[pos:])
    return "".join(out)


def clean_als_text(text: str) -> str:
    """Turn a logbook field into the plain text it says.

    Invariants:

    * Text with no ``&``, no ``<``, no backslash before a quote mark and no
      doubled backslash is returned unchanged, as the same object.
    * HTML entities are decoded until the text stops changing, at most three
      passes, so text the logbook encoded twice decodes fully.
    * After decoding, the logbook's backslash escaping is undone. A run of
      backslashes before ``'`` or ``"`` becomes that quote mark, so ``\\'``,
      ``\\"`` and an encoded ``\\&quot;`` each become one plain quote. Any other
      run of two or more backslashes becomes one backslash. A single backslash
      before any other character is kept.
    * A ``<![CDATA[...]]>`` wrapper is replaced by its content.
    * Decoded text with no allow-listed tag and no comment only has non-breaking
      spaces replaced by spaces; a plain ``<`` or ``&`` stays, and so do line
      endings and indentation.
    * Otherwise the markup becomes line breaks, paragraphs and ``- `` list items,
      a link keeps its address in parentheses, script and style content is
      dropped, and the whitespace is normalised: trailing spaces before a line
      end are removed, blank-line runs collapse to one, and the result is
      stripped.
    * Cleaning is idempotent.

    Args:
        text: A subject or details field as the logbook sent it.

    Returns:
        The field as plain text.
    """
    if not text or ("&" not in text and "<" not in text and not _BACKSLASH_ESCAPE.search(text)):
        return text
    for _ in range(_MAX_DECODE_PASSES):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    text = _BACKSLASH_ESCAPE.sub(_unescape_backslashes, text)
    text = _CDATA.sub(r"\1", text)
    if not _TAG.search(text):
        return text.replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _markup_to_text(text)
    text = text.replace("\xa0", " ")
    text = _TRAILING_SPACE.sub("\n", text)
    text = _BLANK_RUN.sub("\n\n", text)
    return text.strip()


def merge_als_text(subject: str, details: str) -> str:
    """Compose stored entry text from a subject and details.

    Args:
        subject: The entry's subject.
        details: The entry's body.

    Returns:
        Subject, a blank line and details when both are set; otherwise the one
        that is set.
    """
    if subject and details:
        return f"{subject}\n\n{details}"
    return subject or details


def parse_als_categories(category_str: str) -> list[str]:
    """Parse ALS comma-separated categories into array.

    Args:
        category_str: Comma-separated category string

    Returns:
        List of category names
    """
    if not category_str:
        return []
    return [cat.strip() for cat in category_str.split(",") if cat.strip()]


def _is_safe_als_path(path: str) -> bool:
    """Return whether a raw ALS attachment path may be joined onto the eLog prefix.

    A path carrying a URL scheme (``javascript:``, ``file:``, ``https:``) or a
    ``..`` segment, raw or percent-decoded, is unsafe: prefixing would turn it
    into a plausible-looking https url that points somewhere else.
    """
    for candidate in (path, unquote(path)):
        if ":" in re.split(r"[/\\]", candidate, maxsplit=1)[0]:
            return False
        if ".." in re.split(r"[/\\]", candidate):
            return False
    return True


def transform_als_attachments(
    source_attachments: list[dict[str, Any]],
    url_prefix: str,
) -> list[AttachmentInfo]:
    """Transform ALS relative attachment paths to full URLs.

    The raw path is checked before prefixing: a non-string path, a path with a
    URL scheme, or a path with a ``..`` segment is dropped with a debug log, and
    the prefixed url must then be fetchable. An empty path stays as a
    header-only item with url ``""``.

    Args:
        source_attachments: List of attachment dicts from ALS logbook
        url_prefix: Base URL from config (e.g., "https://elog.als.lbl.gov/")

    Returns:
        List of AttachmentInfo dicts with full URLs
    """
    result: list[AttachmentInfo] = []
    for att in source_attachments:
        if not (isinstance(att, dict) and "url" in att):
            continue
        path = att["url"]
        if not isinstance(path, str):
            logger.debug("Dropping ALS attachment with non-string url")
            continue
        filename = path.rsplit("/", 1)[-1] if "/" in path else path
        if not path:
            result.append({"url": "", "filename": filename, "type": None})
            continue
        if not _is_safe_als_path(path):
            logger.debug(f"Dropping ALS attachment with unsafe path: {path!r}")
            continue
        url = url_prefix.rstrip("/") + "/" + path.lstrip("/")
        if not fetchable_url(url, file_source=False):
            logger.debug(f"Dropping ALS attachment with unfetchable url: {url!r}")
            continue
        result.append(
            {
                "url": url,
                "filename": filename,
                "type": guess_mime_type(filename),
            }
        )
    return result


class ALSLogbookAdapter(FacilityAdapter):
    """Adapter for ALS eLog system.

    Handles both file-based (JSONL) and HTTP-based sources.
    HTTP mode supports SOCKS proxy for access through SSH tunnels.
    Supports writing to the ALS olog RPC API when write config is enabled.
    """

    def __init__(self, config: "ARIELConfig") -> None:
        """Initialize the adapter."""
        super().__init__(config)

        if not config.ingestion or not config.ingestion.source_url:
            raise IngestionError(
                "source_url is required for als_logbook adapter",
                source_system=self.source_system_name,
            )

        self.source_url = config.ingestion.source_url
        self.source_type = self._detect_source_type(self.source_url)

        self.merge_subject_details = True
        self.attachment_url_prefix = "https://elog.als.lbl.gov/"
        self.skip_empty_entries = True

        self.chunk_days = config.ingestion.chunk_days or 365
        self.request_timeout = config.ingestion.request_timeout_seconds or 60
        self.max_retries = config.ingestion.max_retries or 3
        self.retry_delay = config.ingestion.retry_delay_seconds or 5

        #: Time ranges the current or most recent ``fetch_entries`` pass could
        #: not read from the source, each no longer than ``MIN_WINDOW_SECONDS``.
        #: Each also counts once in ``unreadable_entries``, so a run that
        #: skipped one records a failure although it completes.
        self.unreadable_ranges: list[tuple[datetime, datetime]] = []

    @property
    def source_system_name(self) -> str:
        """Return the source system identifier."""
        return ALS_SOURCE_SYSTEM

    @property
    def supports_write(self) -> bool:
        """Write is supported when write config is enabled and write_url is set."""
        if not self.config.ingestion or not self.config.ingestion.write:
            return False
        write_cfg = self.config.ingestion.write
        return write_cfg.enabled and bool(write_cfg.write_url)

    def attachment_origins(self) -> frozenset["Origin"]:
        """Return the origin of the eLog attachment prefix.

        ALS attachment paths resolve against ``attachment_url_prefix`` whether
        entries come from a file export or over HTTP, so that is the origin.
        """
        from osprey.services.ariel_search.attachments.fetch import origin_of

        origin = origin_of(self.attachment_url_prefix)
        return frozenset({origin}) if origin is not None else frozenset()

    def _detect_source_type(self, source_url: str) -> Literal["file", "http"]:
        """Detect source type from URL scheme."""
        if source_url.startswith(("http://", "https://")):
            return "http"
        return "file"

    async def fetch_entries(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[EnhancedLogbookEntry]:
        """Fetch entries from ALS logbook source.

        Args:
            since: Only fetch entries after this timestamp
            until: Only fetch entries before this timestamp
            limit: Maximum number of entries to fetch

        Yields:
            EnhancedLogbookEntry objects
        """
        self.unreadable_entries = 0
        self.unreadable_ranges = []
        if self.source_type == "http":
            async for entry in self._fetch_entries_http(since, until, limit):
                yield entry
            return

        path = Path(self.source_url)
        if not path.exists():
            raise IngestionError(
                f"Source file not found: {self.source_url}",
                source_system=self.source_system_name,
            )

        count = 0
        with open(path) as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    entry = self._convert_entry(data)

                    if self.skip_empty_entries and not entry["raw_text"].strip():
                        continue

                    if since and entry["timestamp"] <= since:
                        continue
                    if until and entry["timestamp"] >= until:
                        continue

                    yield entry
                    count += 1

                    if limit and count >= limit:
                        break

                except json.JSONDecodeError as e:
                    self.unreadable_entries += 1
                    logger.warning(f"Invalid JSON at line {line_num}: {e}")
                    continue
                except Exception as e:
                    self.unreadable_entries += 1
                    logger.warning(f"Failed to convert entry at line {line_num}: {e}")
                    continue

    async def create_entry(self, request: "FacilityEntryCreateRequest") -> str:
        """Create an entry in the ALS olog system via RPC.

        Args:
            request: Entry creation request.

        Returns:
            The facility-assigned entry ID from the olog response.

        Raises:
            NotImplementedError: If write config is not enabled.
            AuthenticationRequiredError: If credentials are required but absent.
            IngestionError: If the write fails.
        """
        if not self.supports_write:
            raise NotImplementedError(
                "ALS write support requires write.enabled=true and write.write_url in config"
            )

        write_cfg = self.config.ingestion.write  # type: ignore[union-attr]

        # Prefer per-request credentials, fall back to config/env
        auth_user = request.auth_user or write_cfg.auth_user
        auth_password = request.auth_password or write_cfg.auth_password

        if not auth_user or not auth_password:
            raise AuthenticationRequiredError(
                "OLOG publishing requires credentials. "
                "Provide username and password in the submit form, "
                "or configure ARIEL_WRITE_USER/ARIEL_WRITE_PASSWORD environment variables.",
                source_system=self.source_system_name,
            )

        if request.logbook:
            await self._check_logbook(write_cfg.write_url, request.logbook)  # type: ignore[arg-type]

        xml_payload = self._build_xml_payload(
            author=auth_user,
            password=auth_password,
            subject=request.subject,
            details=request.details,
            logbook=request.logbook,
            categories=request.tags,
        )

        entry_id = await self._post_entry(write_cfg.write_url, xml_payload)  # type: ignore[arg-type]

        logger.info(f"Created ALS olog entry {entry_id}")
        return entry_id

    def _build_xml_payload(
        self,
        *,
        author: str,
        password: str,
        subject: str,
        details: str,
        logbook: str | None = None,
        categories: list[str] | None = None,
        level: str = "Info",
    ) -> str:
        """Build XML payload for the ALS olog RPC API.

        Args:
            author: Username for authentication
            password: Password for authentication
            subject: Entry subject line
            details: Entry details/body
            logbook: Target logbook name
            categories: List of category names
            level: Entry level (default: "Info")

        Returns:
            XML string for the RPC request.
        """
        root = ET.Element("root")
        ET.SubElement(root, "author").text = author
        ET.SubElement(root, "password").text = password

        entry = ET.SubElement(root, "entry")
        ET.SubElement(entry, "subject").text = subject
        ET.SubElement(entry, "details").text = details
        ET.SubElement(entry, "level").text = level

        if logbook:
            logbooks_elem = ET.SubElement(entry, "logbooks")
            ET.SubElement(logbooks_elem, "logbook").text = logbook

        if categories:
            cats_elem = ET.SubElement(entry, "categories")
            for cat in categories:
                ET.SubElement(cats_elem, "category").text = cat

        return ET.tostring(root, encoding="unicode")

    async def _check_logbook(self, write_url: str, logbook: str) -> None:
        """Refuse a logbook the olog does not have, before anything is posted.

        The olog files an entry whose logbooks are all unknown in Operations and
        only says so in a ``<warning>``, so a misspelled logbook would publish
        to the wrong readers. ``op=logbooks`` lists the valid names. When the
        list cannot be read the check is skipped and the post goes ahead: the
        server still drops the unknown name and warns.

        Args:
            write_url: The olog RPC write URL.
            logbook: The requested logbook name.

        Raises:
            IngestionError: If the olog lists its logbooks and ``logbook`` is
                not one of them.
        """
        connector = self._create_connector()
        timeout = aiohttp.ClientTimeout(total=self.request_timeout)
        try:
            async with (
                aiohttp.ClientSession(connector=connector, timeout=timeout) as session,
                session.get(
                    write_url, params={"op": "logbooks"}, ssl=self._ssl_context()
                ) as response,
            ):
                response.raise_for_status()
                listed = json.loads(await response.text())
        except (aiohttp.ClientError, TimeoutError, json.JSONDecodeError) as e:
            logger.debug(f"Could not list olog logbooks, skipping the check: {e}")
            return

        if not isinstance(listed, list):
            logger.debug("olog logbook list is not a list, skipping the check")
            return
        names = [item["name"] for item in listed if isinstance(item, dict) and "name" in item]
        if names and logbook not in names:
            raise IngestionError(
                f"The olog has no logbook {logbook!r}; it has: {', '.join(names)}",
                source_system=self.source_system_name,
            )

    def _read_post_response(self, status: int, body: str) -> str:
        """Return the entry ID from an olog RPC POST response, or raise.

        The olog answers 200 with the entry echoed back carrying its ``<id>``.
        A post that logged nothing answers 401 when the credentials were
        refused and 400 otherwise, with ``<msg>``/``<error>`` elements saying
        why. Olog releases before 3.4.032 answer 200 even then, so the messages
        decide as well as the status.

        Args:
            status: The HTTP status.
            body: The response body.

        Returns:
            The facility-assigned entry ID.

        Raises:
            AuthenticationRequiredError: If the olog refused the credentials.
            IngestionError: If the olog logged nothing, or answered without an ID.
        """
        try:
            root: ET.Element | None = ET.fromstring(body)
        except ET.ParseError:
            root = None

        messages: list[str] = []
        if root is not None:
            id_elem = root.find(".//id")
            if id_elem is not None and id_elem.text and id_elem.text.strip():
                entry_id = id_elem.text.strip()
                for warning in root.iter("warning"):
                    if warning.text:
                        logger.warning(f"ALS olog entry {entry_id}: {warning.text.strip()}")
                return entry_id
            messages = [
                el.text.strip()
                for el in root.iter()
                if el.tag in ("msg", "error") and el.text and el.text.strip()
            ]

        if status == 401 or any(m.startswith("Authentication failed") for m in messages):
            raise AuthenticationRequiredError(
                "OLOG did not accept the username or password. "
                + (" ".join(messages) or "Please check your credentials."),
                source_system=self.source_system_name,
            )
        # Olog releases before 3.4.032 echo the password back, so the body is
        # masked before any of it can reach an error message.
        excerpt = _ECHOED_PASSWORD.sub("<password>***</password>", body).strip()[:500]
        detail = "; ".join(messages) or excerpt or "empty response"
        if status >= 400 or messages:
            raise IngestionError(
                f"ALS olog write failed with HTTP {status}: {detail}",
                source_system=self.source_system_name,
            )
        raise IngestionError(
            "ALS olog answered without an entry ID; the entry may have been created, "
            f"so check the logbook before resubmitting. Response: {detail}",
            source_system=self.source_system_name,
        )

    async def _post_entry(self, write_url: str, xml_payload: str) -> str:
        """POST the XML payload to the ALS olog RPC endpoint.

        The XML goes in the ``xml`` form field. The olog URL-decodes a raw XML
        body before parsing it, which turns every ``+`` in the text into a space
        and decodes any ``%xx``; a form field arrives as written.

        Args:
            write_url: The olog RPC write URL.
            xml_payload: The entry XML.

        Returns:
            Entry ID from the response.

        Raises:
            AuthenticationRequiredError: If the olog refused the credentials.
            IngestionError: If the olog rejected the entry, or the POST fails
                after retries.
        """
        connector = self._create_connector()
        ssl_context = self._ssl_context()

        timeout = aiohttp.ClientTimeout(total=self.request_timeout)
        last_error: Exception | None = None

        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
        ) as session:
            for attempt in range(self.max_retries):
                try:
                    async with session.post(
                        write_url,
                        data={"xml": xml_payload},
                        ssl=ssl_context,
                    ) as response:
                        body = await response.text()
                        return self._read_post_response(response.status, body)

                except IngestionError:
                    raise
                except (aiohttp.ClientError, TimeoutError) as e:
                    last_error = e
                    if attempt < self.max_retries - 1:
                        delay = self.retry_delay * (2**attempt)
                        logger.warning(
                            f"ALS write attempt {attempt + 1}/{self.max_retries} failed, "
                            f"retrying in {delay}s: {e}"
                        )
                        await asyncio.sleep(delay)

        raise IngestionError(
            f"Max retries ({self.max_retries}) exceeded writing to ALS olog: {last_error}",
            source_system=self.source_system_name,
        )

    async def _fetch_entries_http(
        self,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[EnhancedLogbookEntry]:
        """Fetch entries via HTTP from the ALS logbook API.

        Uses time windowing to split large date ranges into manageable chunks.
        Deduplicates entries across windows by entry_id.

        Args:
            since: Only fetch entries after this timestamp (default: 2003-01-01)
            until: Only fetch entries before this timestamp (default: now)
            limit: Maximum number of entries to fetch

        Yields:
            EnhancedLogbookEntry objects
        """
        start_date = since or ALS_LOGBOOK_START_DATE
        # Ensure timezone-aware for comparison with end_date
        if start_date.tzinfo is None:
            start_date = start_date.replace(tzinfo=UTC)
        end_date = until or datetime.now(UTC)
        if end_date.tzinfo is None:
            end_date = end_date.replace(tzinfo=UTC)

        windows = self._generate_time_windows(start_date, end_date)
        logger.info(
            f"Fetching ALS logbook entries from {start_date.isoformat()} to {end_date.isoformat()} "
            f"in {len(windows)} window(s)"
        )

        seen_ids: set[str] = set()
        count = 0

        connector = self._create_connector()
        ssl_context = self._ssl_context()

        timeout = aiohttp.ClientTimeout(total=self.request_timeout)

        async with aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
        ) as session:
            for window_start, window_end in windows:
                try:
                    entries_data = await self._fetch_window_around_unreadable(
                        session, window_start, window_end, ssl_context
                    )
                except IngestionError:
                    raise
                except Exception as e:
                    logger.error(f"Failed to fetch window {window_start}-{window_end}: {e}")
                    continue

                for data in entries_data:
                    entry_id = str(data.get("id", ""))

                    if entry_id in seen_ids:
                        continue
                    seen_ids.add(entry_id)

                    try:
                        entry = self._convert_entry(data)

                        if self.skip_empty_entries and not entry["raw_text"].strip():
                            continue

                        yield entry
                        count += 1

                        if limit and count >= limit:
                            logger.info(f"Reached limit of {limit} entries")
                            return

                    except Exception as e:
                        self.unreadable_entries += 1
                        logger.warning(f"Failed to convert entry {entry_id}: {e}")
                        continue

        logger.info(f"Fetched {count} entries from ALS logbook API")

    def _generate_time_windows(
        self, start_date: datetime, end_date: datetime
    ) -> list[tuple[datetime, datetime]]:
        """Generate time windows for chunked API requests.

        Args:
            start_date: Start of date range
            end_date: End of date range

        Returns:
            List of (window_start, window_end) tuples
        """
        windows: list[tuple[datetime, datetime]] = []
        window_start = start_date

        while window_start < end_date:
            window_end = min(window_start + timedelta(days=self.chunk_days), end_date)
            windows.append((window_start, window_end))
            window_start = window_end

        return windows

    async def _fetch_window_with_retry(
        self,
        session: aiohttp.ClientSession,
        window_start: datetime,
        window_end: datetime,
        ssl_context: ssl.SSLContext | bool,
    ) -> list[dict[str, Any]]:
        """Fetch a single time window with exponential backoff retry.

        Args:
            session: aiohttp session
            window_start: Start of window
            window_end: End of window
            ssl_context: SSL context for HTTPS requests

        Returns:
            List of entry dictionaries from API

        Raises:
            IngestionError: After max retries exceeded or on 4xx errors
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                return await self._fetch_window(session, window_start, window_end, ssl_context)
            except aiohttp.ClientResponseError as e:
                if 400 <= e.status < 500:
                    # Don't retry 4xx errors
                    raise IngestionError(
                        f"HTTP {e.status} error from ALS API: {e.message}",
                        source_system=self.source_system_name,
                    ) from e
                last_error = e
            except (aiohttp.ClientError, TimeoutError) as e:
                last_error = e

            delay = self.retry_delay * (2**attempt)
            logger.warning(
                f"Attempt {attempt + 1}/{self.max_retries} failed for window "
                f"{window_start.isoformat()}-{window_end.isoformat()}, "
                f"retrying in {delay}s: {last_error}"
            )
            await asyncio.sleep(delay)

        raise WindowUnanswered(
            f"Max retries ({self.max_retries}) exceeded fetching ALS logbook: {last_error}",
            source_system=self.source_system_name,
        )

    async def _fetch_window_around_unreadable(
        self,
        session: aiohttp.ClientSession,
        window_start: datetime,
        window_end: datetime,
        ssl_context: ssl.SSLContext | bool,
    ) -> list[dict[str, Any]]:
        """Fetch a window, and read around the part of it the source cannot answer.

        A source can fail on one stored entry: every window that holds it gets
        no answer, however often it is asked, while every other window is
        served. Failing the run on such a window would stop ingestion at that
        entry for good. So a window that stays unanswered is halved until the
        unanswered part is no longer than ``MIN_WINDOW_SECONDS``; that part is
        skipped and recorded, everything around it is returned.

        A source that is down answers no window at all. Before each split and
        before each skip the adapter asks for a short window beside the failing
        one; when that gets no answer either, the failure is raised unchanged
        and nothing is skipped.

        Raises:
            IngestionError: On a 4xx answer, or when the source is not answering.
        """
        try:
            return await self._fetch_window_with_retry(
                session, window_start, window_end, ssl_context
            )
        except WindowUnanswered:
            if not await self._source_answers(session, window_end, ssl_context):
                raise
        logger.warning(
            f"Window {window_start.isoformat()}-{window_end.isoformat()} stays unanswered "
            f"while the source answers beside it; splitting it"
        )
        return await self._split_window(session, window_start, window_end, ssl_context)

    async def _split_window(
        self,
        session: aiohttp.ClientSession,
        window_start: datetime,
        window_end: datetime,
        ssl_context: ssl.SSLContext | bool,
    ) -> list[dict[str, Any]]:
        """Return what the source serves of a window it does not answer whole."""
        span = (window_end - window_start).total_seconds()
        if span <= MIN_WINDOW_SECONDS:
            # The smallest part is asked with every retry before it is given up.
            try:
                return await self._fetch_window_with_retry(
                    session, window_start, window_end, ssl_context
                )
            except WindowUnanswered:
                if not await self._source_answers(session, window_end, ssl_context):
                    raise
            self.unreadable_ranges.append((window_start, window_end))
            self.unreadable_entries += 1
            logger.error(
                f"Skipped {window_start.isoformat()}-{window_end.isoformat()}: the source "
                f"answers no request for this range. Entries in it are not ingested."
            )
            return []

        middle = window_start + timedelta(seconds=int(span // 2))
        entries: list[dict[str, Any]] = []
        for part_start, part_end in ((window_start, middle), (middle, window_end)):
            try:
                entries.extend(await self._fetch_window(session, part_start, part_end, ssl_context))
            except aiohttp.ClientResponseError as e:
                if 400 <= e.status < 500:
                    raise IngestionError(
                        f"HTTP {e.status} error from ALS API: {e.message}",
                        source_system=self.source_system_name,
                    ) from e
                entries.extend(
                    await self._split_unanswered_part(session, part_start, part_end, ssl_context, e)
                )
            except (aiohttp.ClientError, TimeoutError) as e:
                entries.extend(
                    await self._split_unanswered_part(session, part_start, part_end, ssl_context, e)
                )
        return entries

    async def _split_unanswered_part(
        self,
        session: aiohttp.ClientSession,
        part_start: datetime,
        part_end: datetime,
        ssl_context: ssl.SSLContext | bool,
        error: Exception,
    ) -> list[dict[str, Any]]:
        """Split one unanswered half further, unless the source has stopped answering."""
        if not await self._source_answers(session, part_end, ssl_context):
            raise WindowUnanswered(
                f"The source stopped answering while a window was split: {error}",
                source_system=self.source_system_name,
            )
        return await self._split_window(session, part_start, part_end, ssl_context)

    async def _source_answers(
        self,
        session: aiohttp.ClientSession,
        at: datetime,
        ssl_context: ssl.SSLContext | bool,
    ) -> bool:
        """Whether the source answers a one-second window that starts at ``at``."""
        try:
            await self._fetch_window(session, at, at + timedelta(seconds=1), ssl_context)
        except (aiohttp.ClientError, TimeoutError):
            return False
        return True

    async def _fetch_window(
        self,
        session: aiohttp.ClientSession,
        window_start: datetime,
        window_end: datetime,
        ssl_context: ssl.SSLContext | bool,
    ) -> list[dict[str, Any]]:
        """Fetch a single time window from the ALS logbook API.

        Args:
            session: aiohttp session
            window_start: Start of window
            window_end: End of window
            ssl_context: SSL context for HTTPS requests

        Returns:
            List of entry dictionaries from API
        """
        start_ts = int(window_start.timestamp())
        end_ts = int(window_end.timestamp())

        params = {
            "op": "retrieve",
            "start": str(start_ts),
            "end": str(end_ts),
        }

        logger.debug(
            f"Fetching ALS logbook window: {window_start.isoformat()} to {window_end.isoformat()}"
        )

        async with session.get(self.source_url, params=params, ssl=ssl_context) as response:
            response.raise_for_status()

            # ALS OLOG returns text/html content-type even for valid JSON,
            # and returns actual HTML for empty date ranges. Parse permissively.
            body = await response.text()
            body = body.strip()
            if not body or body.startswith(("<", "<!")):
                logger.debug(
                    f"Window {window_start.isoformat()}-{window_end.isoformat()}: "
                    f"HTML or empty response, treating as empty"
                )
                return []

            try:
                data = json.loads(body)
            except json.JSONDecodeError:
                logger.debug(
                    f"Window {window_start.isoformat()}-{window_end.isoformat()}: "
                    f"non-JSON response, treating as empty"
                )
                return []

            if not isinstance(data, list):
                logger.warning(f"Unexpected response type: {type(data)}, expected list")
                return []

            logger.debug(f"Fetched {len(data)} entries from window")
            return data

    def _convert_entry(self, data: dict[str, Any]) -> EnhancedLogbookEntry:
        """Convert ALS JSON entry to EnhancedLogbookEntry."""
        now = datetime.now(UTC)

        # ALS uses a Unix epoch STRING (not int)
        timestamp = parse_entry_time(data.get("timestamp"))

        subject = clean_als_text(data.get("subject") or "")
        details = clean_als_text(data.get("details") or "")
        if self.merge_subject_details:
            raw_text = merge_als_text(subject, details)
        else:
            raw_text = subject or details

        categories = parse_als_categories(data.get("category", ""))

        # Handle "0" as null for tag and linkedto
        tag = data.get("tag")
        if tag == "0":
            tag = None

        linked_to = data.get("linkedto")
        if linked_to == "0":
            linked_to = None

        source_attachments = data.get("attachments", [])
        attachments = transform_als_attachments(
            source_attachments,
            self.attachment_url_prefix,
        )

        metadata: dict[str, Any] = {}
        if subject:
            metadata["subject"] = subject
        if data.get("level"):
            metadata["level"] = data["level"]
        if categories:
            metadata["categories"] = categories
        if tag:
            metadata["loto_tag"] = tag
        if linked_to:
            metadata["linked_to"] = linked_to

        if data.get("metadata") and isinstance(data["metadata"], dict):
            metadata.update(data["metadata"])

        return {
            "entry_id": str(data.get("id", "")),
            "source_system": self.source_system_name,
            "timestamp": timestamp,
            "author": data.get("author", ""),
            "raw_text": raw_text,
            "attachments": attachments,
            "metadata": metadata,
            "created_at": now,
            "updated_at": now,
        }
