"""The ``requests:`` config keys, read in one place.

Six keys, none required:

* ``requests.enabled`` — the one switch for the feature, on unless spelled off;
* ``requests.mirror.tracker`` — where the record service mirrors requests: a
  GitHub repository spelled ``owner/name`` or a GitLab project's ``http(s)``
  URL (gitlab.com or self-hosted). No default: unset, nothing is mirrored and
  no outbound call is made. It is not the Feedback tracker
  (``web.feedback.*``), which a person files to by themselves and may be
  public; the mirror carries logins and machine facts;
* ``requests.mirror.token_env`` — the *name* of the environment variable that
  holds the mirror's token. The value is never read here;
* ``requests.changes.repository`` — the repository holding the facility's
  limits file, in the tracker's two forms, where the record service prepares a
  limit change on a branch. No default: unset, no change is prepared;
* ``requests.changes.token_env`` — the *name* of the variable holding that
  repository's token;
* ``requests.changes.limits_path`` — the limits file's path inside the
  repository, relative, default ``facility/limits.yaml``.

Prepared changes are on only when the repository and the token variable are
both set (:attr:`ChangesSettings.on`); one without the other is logged naming
the missing key, as is a limits path that is absolute or climbs out with
``..``, which also turns them off.

:func:`requests_settings` reads them all from a rendered config and answers
whether the feature is on for the deployment. Whether a person is behind a
login is the agent record's answer, not this module's.

The reader is lenient: a malformed value is logged and read as the key's
default, so one typo never takes the feature down. A malformed tracker reads as
no mirror, which is the safe side — nothing leaves the deployment.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from osprey_connectors.connection import ENV_NAME_RE

logger = logging.getLogger(__name__)

#: The top-level key of the rendered ``config.yml``.
REQUESTS_BLOCK = "requests"

#: The feature's switch.
ENABLED_KEY = "requests.enabled"

#: The tracker the record service mirrors requests to.
MIRROR_TRACKER_KEY = "requests.mirror.tracker"

#: The name of the environment variable holding the mirror's token.
MIRROR_TOKEN_ENV_KEY = "requests.mirror.token_env"  # noqa: S105 -- a config key, not a secret

#: The repository prepared limit changes are committed to.
CHANGES_REPOSITORY_KEY = "requests.changes.repository"

#: The name of the environment variable holding that repository's token.
CHANGES_TOKEN_ENV_KEY = "requests.changes.token_env"  # noqa: S105 -- a config key, not a secret

#: The limits file's path inside that repository.
CHANGES_LIMITS_PATH_KEY = "requests.changes.limits_path"

#: Where the limits file sits in a repository that does not spell the path.
DEFAULT_LIMITS_PATH = "facility/limits.yaml"

#: The feature is on in a deployment that does not spell the switch.
DEFAULT_ENABLED = True

#: Tracker kinds, in the spelling the Feedback trackers use.
TRACKER_GITHUB = "github"
TRACKER_GITLAB = "gitlab"


@dataclass(frozen=True)
class MirrorTracker:
    """A parsed ``requests.mirror.tracker``.

    Attributes:
        kind: :data:`TRACKER_GITHUB` or :data:`TRACKER_GITLAB`.
        target: The ``owner/name`` repository (GitHub) or the project's base
            URL without a trailing slash (GitLab).
    """

    kind: str
    target: str

    @property
    def display_name(self) -> str:
        """The tracker as a person reads it: ``owner/name`` or ``host/group/project``."""
        if self.kind == TRACKER_GITLAB:
            return self.target.split("://", 1)[1]
        return self.target


@dataclass(frozen=True)
class ChangesSettings:
    """The ``requests.changes`` keys.

    Attributes:
        repository: The repository holding the limits file, or ``None``.
        token_env: The name of the variable holding its token, or ``None``.
            Never the token itself.
        limits_path: The limits file's path inside the repository, or
            ``None`` when the key is malformed, which turns prepared changes
            off.
    """

    repository: MirrorTracker | None = None
    token_env: str | None = None
    limits_path: str | None = DEFAULT_LIMITS_PATH

    @property
    def on(self) -> bool:
        """Whether limit changes are prepared: a repository, a token variable, a path."""
        return (
            self.repository is not None
            and self.token_env is not None
            and self.limits_path is not None
        )


@dataclass(frozen=True)
class RequestsSettings:
    """The ``requests:`` keys as one deployment reads them.

    Attributes:
        enabled: Whether the feature is on for this deployment.
        mirror: The tracker requests are mirrored to, or ``None`` for none.
        token_env: The name of the variable holding the mirror's token, or
            ``None`` when unset. Never the token itself.
        changes: The ``requests.changes`` keys.
    """

    enabled: bool = DEFAULT_ENABLED
    mirror: MirrorTracker | None = None
    token_env: str | None = None
    changes: ChangesSettings = ChangesSettings()

    @property
    def mirror_tracker(self) -> str | None:
        """The mirror tracker's display name, or ``None`` when none is set."""
        return self.mirror.display_name if self.mirror is not None else None


def requests_settings(config: Mapping[str, Any] | None) -> RequestsSettings:
    """Read ``requests.enabled`` and the ``requests.mirror`` and ``requests.changes`` keys.

    Args:
        config: The rendered config as a nested mapping, or ``None``.

    Returns:
        The settings; every key the config does not spell, or spells in a
        shape this reader cannot use, takes its default.
    """
    block = _mapping(config, REQUESTS_BLOCK, REQUESTS_BLOCK) if config is not None else {}
    mirror = _mapping(block, "mirror", "requests.mirror")
    return RequestsSettings(
        enabled=_enabled(block.get("enabled")),
        mirror=_tracker(mirror.get("tracker"), MIRROR_TRACKER_KEY, "mirroring nothing"),
        token_env=_token_env(mirror.get("token_env"), MIRROR_TOKEN_ENV_KEY),
        changes=_changes(_mapping(block, "changes", "requests.changes")),
    )


def requests_enabled(config: Mapping[str, Any] | None) -> bool:
    """Whether the feature is on for the deployment whose rendered config is *config*."""
    return requests_settings(config).enabled


def _mapping(parent: Mapping[str, Any], key: str, dotted: str) -> Mapping[str, Any]:
    value = parent.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        logger.warning("%s is %r, not a mapping; ignoring it", dotted, value)
        return {}
    return value


def _enabled(value: object) -> bool:
    if value is None:
        return DEFAULT_ENABLED
    if not isinstance(value, bool):
        logger.warning(
            "%s is %r, not true or false; reading it as %s", ENABLED_KEY, value, DEFAULT_ENABLED
        )
        return DEFAULT_ENABLED
    return value


def _changes(block: Mapping[str, Any]) -> ChangesSettings:
    off = "preparing no limit changes"
    repository = _tracker(block.get("repository"), CHANGES_REPOSITORY_KEY, off)
    token_env = _token_env(block.get("token_env"), CHANGES_TOKEN_ENV_KEY)
    limits_path = _limits_path(block.get("limits_path"))
    if repository is not None and token_env is None:
        logger.warning(
            "%s is set and %s is not; %s", CHANGES_REPOSITORY_KEY, CHANGES_TOKEN_ENV_KEY, off
        )
    elif token_env is not None and repository is None:
        logger.warning(
            "%s is set and %s is not; %s", CHANGES_TOKEN_ENV_KEY, CHANGES_REPOSITORY_KEY, off
        )
    return ChangesSettings(repository=repository, token_env=token_env, limits_path=limits_path)


def _limits_path(value: object) -> str | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_LIMITS_PATH
    text = value.strip() if isinstance(value, str) else ""
    parts = text.split("/")
    if (
        not text
        or text.startswith(("/", "\\"))
        or "\\" in text
        or (len(text) > 1 and text[1] == ":")
        or any(part in ("", ".", "..") for part in parts)
    ):
        logger.warning(
            "%s is %r, not a relative path inside the repository; preparing no limit changes",
            CHANGES_LIMITS_PATH_KEY,
            value,
        )
        return None
    return text


def _tracker(value: object, key: str, off: str) -> MirrorTracker | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    tracker = _parse_tracker(value.strip()) if isinstance(value, str) else None
    if tracker is None:
        logger.warning(
            "%s is %r, neither an owner/name repository nor an http(s) project URL; %s",
            key,
            value,
            off,
        )
    return tracker


def _parse_tracker(text: str) -> MirrorTracker | None:
    if any(ch.isspace() for ch in text):
        return None
    if text.startswith(("http://", "https://")):
        scheme, _, rest = text.partition("://")
        rest = rest.rstrip("/")
        host, _, path = rest.partition("/")
        if not host or not path:
            return None
        return MirrorTracker(kind=TRACKER_GITLAB, target=f"{scheme}://{rest}")
    if "://" in text:
        return None
    parts = text.split("/")
    if len(parts) != 2 or not all(parts):
        return None
    return MirrorTracker(kind=TRACKER_GITHUB, target=text)


def _token_env(value: object, key: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not ENV_NAME_RE.match(value.strip()):
        logger.warning("%s is %r, not an environment variable name; ignoring it", key, value)
        return None
    return value.strip()
