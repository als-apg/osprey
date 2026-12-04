"""The ``requests:`` config keys, read in one place.

Three keys, none required:

* ``requests.enabled`` — the one switch for the feature, on unless spelled off;
* ``requests.mirror.tracker`` — where the record service mirrors requests: a
  GitHub repository spelled ``owner/name`` or a GitLab project's ``http(s)``
  URL (gitlab.com or self-hosted). No default: unset, nothing is mirrored and
  no outbound call is made. It is not the Feedback tracker
  (``web.feedback.*``), which a person files to by themselves and may be
  public; the mirror carries logins and machine facts;
* ``requests.mirror.token_env`` — the *name* of the environment variable that
  holds the mirror's token. The value is never read here.

:func:`requests_settings` reads all three from a rendered config and answers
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
class RequestsSettings:
    """The ``requests:`` keys as one deployment reads them.

    Attributes:
        enabled: Whether the feature is on for this deployment.
        mirror: The tracker requests are mirrored to, or ``None`` for none.
        token_env: The name of the variable holding the mirror's token, or
            ``None`` when unset. Never the token itself.
    """

    enabled: bool = DEFAULT_ENABLED
    mirror: MirrorTracker | None = None
    token_env: str | None = None

    @property
    def mirror_tracker(self) -> str | None:
        """The mirror tracker's display name, or ``None`` when none is set."""
        return self.mirror.display_name if self.mirror is not None else None


def requests_settings(config: Mapping[str, Any] | None) -> RequestsSettings:
    """Read ``requests.enabled``, ``requests.mirror.tracker`` and ``requests.mirror.token_env``.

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
        mirror=_tracker(mirror.get("tracker")),
        token_env=_token_env(mirror.get("token_env")),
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


def _tracker(value: object) -> MirrorTracker | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    tracker = _parse_tracker(value.strip()) if isinstance(value, str) else None
    if tracker is None:
        logger.warning(
            "%s is %r, neither an owner/name repository nor an http(s) project URL; "
            "mirroring nothing",
            MIRROR_TRACKER_KEY,
            value,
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


def _token_env(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not ENV_NAME_RE.match(value.strip()):
        logger.warning(
            "%s is %r, not an environment variable name; ignoring it", MIRROR_TOKEN_ENV_KEY, value
        )
        return None
    return value.strip()
