"""Tests for deploy-time web-terminal auth credential provisioning."""

from __future__ import annotations

import logging
import os
import stat
import threading
from pathlib import Path

import pytest

from osprey.deployment.dotenv import (
    DEPLOY_MINTED_BANNER,
    ENV_AUTH_BANNER,
    append_profile_env,
    dotenv_line_var,
    env_file_lock,
    env_lock_path,
)
from osprey.deployment.web_terminals.auth_credentials import (
    _HASH_HEADER,
    AUTH_ENV_FILENAME,
    PW_PLAINTEXT_VAR_PREFIX,
    SESSION_SECRET_VAR,
    STATE_SECRET_VAR,
    TERMINAL_SECRET_VAR_PREFIX,
    SeededLoginsReport,
    _advisory_dotenv,
    ensure_auth_credentials,
    ensure_auth_session_secrets,
    ensure_terminal_secrets,
    published_passwords,
    purge_auth_credentials,
    purge_orphan_terminal_secrets,
    purge_terminal_secret,
    retired_password_default_errors,
    seeded_logins_report,
    seeded_password_users,
    set_auth_password,
)
from osprey.services.auth_sidecar.passwords import (
    FIELD_SEP,
    SCHEME,
    generation_tag,
    hash_password,
    verify_password,
)
from osprey.services.auth_sidecar.roster_env import PW_HASH_VAR_PREFIX
from osprey_connectors.dotenv import ENV_LOCAL_FILENAME, parse_dotenv_file

# The unwritable-file cases below rely on the OS honoring a read-only mode.
# root ignores it, so those assertions would be vacuous there.
running_as_root = hasattr(os, "geteuid") and os.geteuid() == 0

BROKEN_HASH = "scrypt.16384.8.1.c2FsdA"
"""A stored hash cut to five fields: provisioned, and impossible to evaluate."""

#: Bytes `parse_dotenv_file` cannot decode, so reading them raises.
_UNREADABLE_DOTENV = b"\xff\xfe not a dotenv file"


class Echo:
    """Collects the one-time minted-password notices."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, message: str) -> None:
        self.lines.append(message)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def read_auth_env(project_root: Path) -> dict[str, str]:
    return parse_dotenv_file(project_root / AUTH_ENV_FILENAME)


def file_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_mints_hash_for_a_user_with_no_credential(tmp_path: Path) -> None:
    echo = Echo()

    result = ensure_auth_credentials(["alice"], tmp_path, echo=echo)

    assert result.minted == ("alice",)
    assert result.hashed_from_plaintext == ()
    assert result.preexisting == ()
    assert result.missing == ()
    assert result.changed is True
    assert result.env_auth_path == tmp_path / AUTH_ENV_FILENAME

    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert stored.startswith(f"{SCHEME}{FIELD_SEP}")


def test_no_env_auth_value_contains_a_dollar_sign(tmp_path: Path) -> None:
    """Every value in ``.env.auth`` must encode without ``$`` — a whole-file rule.

    The rendered compose overlay hands this file to the sidecar as an
    ``env_file``, and Docker Compose interpolates ``${...}`` in env_file values:
    each ``$`` followed by an identifier character is replaced with the empty
    string. A ``$``-bearing secret therefore arrives at the container truncated,
    and the failure is invisible from the host — the file on disk is correct,
    every unit test that reads it passes, and only the login refuses.

    Asserted over the FILE rather than over the hash alone because the hash was
    merely the first value to hit it: the signing secrets share this file, and
    so will anything added later. Base64url (``A-Za-z0-9-_``) and the ``.``
    separator are both safe; a future encoding that reaches for ``$`` is not.
    """
    ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())
    ensure_auth_session_secrets(tmp_path)

    offenders = {name: value for name, value in read_auth_env(tmp_path).items() if "$" in value}
    assert offenders == {}, (
        f"{AUTH_ENV_FILENAME} values containing '$' would be truncated by compose "
        f"env_file interpolation before the sidecar ever reads them: {sorted(offenders)}"
    )


def test_env_auth_is_created_0600(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert file_mode(tmp_path / AUTH_ENV_FILENAME) == 0o600


def test_existing_env_auth_with_loose_mode_is_tightened(tmp_path: Path) -> None:
    env_auth = tmp_path / AUTH_ENV_FILENAME
    env_auth.write_text(f"{PW_HASH_VAR_PREFIX}ALICE=scrypt.16384.8.1.AAAA.AAAB\n")
    env_auth.chmod(0o644)

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.changed is False  # a permission fix is not a content change
    assert file_mode(env_auth) == 0o600


def test_minted_password_is_printed_exactly_once_and_verifies(tmp_path: Path) -> None:
    echo = Echo()

    ensure_auth_credentials(["alice"], tmp_path, echo=echo)

    # Recover the printed password from the notice, then prove it is the one
    # the stored hash accepts.
    notice = next(line for line in echo.lines if "'alice'" in line)
    password = notice.rsplit(": ", 1)[1]
    assert password.isalnum()  # dotenv-safe, no transcription lookalikes
    assert echo.text.count(password) == 1

    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert verify_password(password, stored)
    assert not verify_password("wrong-password", stored)


def test_minted_password_never_reaches_the_log(tmp_path: Path, caplog) -> None:
    echo = Echo()

    with caplog.at_level("DEBUG"):
        ensure_auth_credentials(["alice"], tmp_path, echo=echo)

    # Prove the instrument works before asserting on what it did NOT capture.
    assert f"{PW_HASH_VAR_PREFIX}ALICE" in caplog.text

    password = next(line for line in echo.lines if "'alice'" in line).rsplit(": ", 1)[1]
    assert password not in caplog.text
    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert stored not in caplog.text


def test_an_unevaluable_existing_hash_is_kept_and_named(tmp_path: Path, caplog) -> None:
    """An entry the login service cannot read is the operator's to replace: it
    is kept byte for byte and named, never re-minted."""
    env_auth = tmp_path / AUTH_ENV_FILENAME
    env_auth.write_text(f"{PW_HASH_VAR_PREFIX}ALICE={BROKEN_HASH}\n")
    before = env_auth.read_bytes()
    echo = Echo()

    with caplog.at_level(logging.WARNING):
        result = ensure_auth_credentials(["alice"], tmp_path, echo=echo)

    assert result.preexisting == ("alice",)
    assert result.minted == ()
    assert result.changed is False
    assert env_auth.read_bytes() == before
    assert f"{PW_HASH_VAR_PREFIX}ALICE" in caplog.text
    assert "osprey users passwd alice" in caplog.text
    assert "c2FsdA" not in caplog.text


def test_plaintext_from_project_dotenv_is_hashed_in(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=operator-choice\n")
    echo = Echo()

    result = ensure_auth_credentials(["alice"], tmp_path, echo=echo)

    assert result.hashed_from_plaintext == ("alice",)
    assert result.minted == ()
    assert result.changed is True

    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert verify_password("operator-choice", stored)
    # The plaintext is neither echoed nor copied into the sidecar's env file.
    assert "operator-choice" not in echo.text
    assert "operator-choice" not in (tmp_path / AUTH_ENV_FILENAME).read_text()


def test_existing_hash_wins_over_plaintext(tmp_path: Path) -> None:
    existing = f"{PW_HASH_VAR_PREFIX}ALICE=scrypt.16384.8.1.AAAA.AAAB"
    (tmp_path / AUTH_ENV_FILENAME).write_text(f"{existing}\n")
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=operator-choice\n")

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.preexisting == ("alice",)
    assert result.changed is False
    assert read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"] == existing.split("=", 1)[1]


def test_plaintext_wins_over_minting(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}BOB=bobs-password\n")
    echo = Echo()

    result = ensure_auth_credentials(["alice", "bob"], tmp_path, echo=echo)

    assert result.minted == ("alice",)
    assert result.hashed_from_plaintext == ("bob",)
    assert "'bob'" not in echo.text


def test_rerun_is_idempotent_and_reports_no_change(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())
    before = (tmp_path / AUTH_ENV_FILENAME).read_text()

    echo = Echo()
    result = ensure_auth_credentials(["alice", "bob"], tmp_path, echo=echo)

    assert result.changed is False
    assert result.preexisting == ("alice", "bob")
    assert result.minted == ()
    assert echo.lines == []
    assert (tmp_path / AUTH_ENV_FILENAME).read_text() == before


def test_only_the_missing_user_is_appended(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())
    alice_hash = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]

    result = ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())

    assert result.preexisting == ("alice",)
    assert result.minted == ("bob",)
    stored = read_auth_env(tmp_path)
    assert stored[f"{PW_HASH_VAR_PREFIX}ALICE"] == alice_hash
    assert stored[f"{PW_HASH_VAR_PREFIX}BOB"].startswith(f"{SCHEME}{FIELD_SEP}")


def test_a_created_file_starts_with_the_readme_header_once(tmp_path: Path) -> None:
    """Creation stamps the file-top header ahead of the per-block banners;
    later appends (the signing secrets here) never add a second copy."""
    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())
    ensure_auth_session_secrets(tmp_path)

    text = (tmp_path / AUTH_ENV_FILENAME).read_text(encoding="utf-8")
    assert text.startswith(ENV_AUTH_BANNER)
    assert text.count(ENV_AUTH_BANNER) == 1


def test_an_existing_file_is_not_stamped_with_the_readme_header(tmp_path: Path) -> None:
    (tmp_path / AUTH_ENV_FILENAME).write_text("# hand-written\n", encoding="utf-8")

    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    text = (tmp_path / AUTH_ENV_FILENAME).read_text(encoding="utf-8")
    assert ENV_AUTH_BANNER not in text
    assert text.startswith("# hand-written\n")


def test_append_to_a_file_without_a_trailing_newline(tmp_path: Path) -> None:
    (tmp_path / AUTH_ENV_FILENAME).write_text("# hand-written, no trailing newline")

    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert f"{PW_HASH_VAR_PREFIX}ALICE" in read_auth_env(tmp_path)
    text = (tmp_path / AUTH_ENV_FILENAME).read_text()
    assert "newline#" not in text  # the appended block starts on its own line


def test_a_hash_in_the_process_env_does_not_suppress_minting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sidecar reads .env.auth only, so a hash visible just to this process
    # must not stand in for a persisted one.
    monkeypatch.setenv(f"{PW_HASH_VAR_PREFIX}ALICE", "scrypt.16384.8.1.AAAA.AAAB")

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.minted == ("alice",)
    assert read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"] != "scrypt.16384.8.1.AAAA.AAAB"


def test_plaintext_is_not_read_from_the_process_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stray exported variable must not silently become a deployed credential.
    monkeypatch.setenv(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE", "exported-password")

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.minted == ("alice",)
    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert not verify_password("exported-password", stored)


def test_a_user_listed_twice_is_provisioned_once(tmp_path: Path) -> None:
    result = ensure_auth_credentials(["alice", "alice"], tmp_path, echo=Echo())

    assert result.minted == ("alice",)
    text = (tmp_path / AUTH_ENV_FILENAME).read_text()
    assert text.count(f"{PW_HASH_VAR_PREFIX}ALICE=") == 1


def test_empty_roster_writes_nothing(tmp_path: Path) -> None:
    result = ensure_auth_credentials([], tmp_path, echo=Echo())

    assert result.changed is False
    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


@pytest.mark.parametrize(
    "username",
    [
        "Alice",
        "al ice",
        "-alice",
        "alice.b",
        "_alice",
        # The charset gate is a `fullmatch`, not a `match`.
        #
        # Python's `$` also matches *before* a trailing newline, so a `match` would let
        # "alice\n" through this deploy-path gate and on into an nginx location key.
        "alice\n",
    ],
)
def test_invalid_username_charset_raises(tmp_path: Path, username: str) -> None:
    with pytest.raises(RuntimeError, match="Refusing to deploy"):
        ensure_auth_credentials([username], tmp_path, echo=Echo())

    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


def test_env_var_suffix_collision_raises_naming_both_users(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError) as excinfo:
        ensure_auth_credentials(["alice-b", "alice_b"], tmp_path, echo=Echo())

    message = str(excinfo.value)
    assert "'alice-b'" in message
    assert "'alice_b'" in message
    assert f"{PW_HASH_VAR_PREFIX}ALICE_B" in message
    # Nothing is written when the roster is ambiguous.
    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_unwritable_env_auth_reports_missing_without_raising(tmp_path: Path) -> None:
    env_auth = tmp_path / AUTH_ENV_FILENAME
    env_auth.write_text("# pre-existing\n")
    env_auth.chmod(0o400)
    echo = Echo()
    try:
        result = ensure_auth_credentials(["alice", "bob"], tmp_path, echo=echo)
    finally:
        env_auth.chmod(0o600)

    assert result.missing == ("alice", "bob")
    assert result.changed is False
    assert result.minted == ()
    # A password that could not be persisted is never shown to the operator.
    assert echo.lines == []


def test_empty_hash_value_is_re_minted_and_the_new_entry_wins(tmp_path: Path) -> None:
    # An empty value is not an established credential — left alone it would
    # lock the user out permanently. The re-minted entry is appended after the
    # empty one, and last assignment wins for the parser the sidecar shares.
    (tmp_path / AUTH_ENV_FILENAME).write_text(f"{PW_HASH_VAR_PREFIX}ALICE=\n")
    echo = Echo()

    result = ensure_auth_credentials(["alice"], tmp_path, echo=echo)

    assert result.minted == ("alice",)
    assert result.preexisting == ()
    assert result.changed is True

    password = next(line for line in echo.lines if "'alice'" in line).rsplit(": ", 1)[1]
    assert verify_password(password, read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"])


def test_whitespace_padded_plaintext_is_trimmed_before_hashing(tmp_path: Path) -> None:
    # The trim makes the stored hash match what the operator types at the
    # prompt, rather than a value only a copy-paste could reproduce.
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=  padded-password  \n")

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.hashed_from_plaintext == ("alice",)
    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert verify_password("padded-password", stored)
    assert not verify_password("  padded-password  ", stored)


def test_whitespace_only_plaintext_falls_through_to_minting(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f'{PW_PLAINTEXT_VAR_PREFIX}ALICE="   "\n')

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.minted == ("alice",)
    assert result.hashed_from_plaintext == ()


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_a_failing_chmod_does_not_break_the_reported_not_raised_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On a read-only filesystem the append AND the trailing permission fix both
    # fail. The write failure must still surface through `missing` rather than
    # as an escaping OSError from the last statement in the function.
    env_auth = tmp_path / AUTH_ENV_FILENAME
    env_auth.write_text("# pre-existing\n")
    env_auth.chmod(0o400)

    real_chmod = os.chmod

    def failing_chmod(path, mode, *args, **kwargs):
        if str(path) == str(env_auth):
            raise OSError(30, "Read-only file system")
        return real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", failing_chmod)
    try:
        result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())
    finally:
        monkeypatch.undo()
        env_auth.chmod(0o600)

    assert result.missing == ("alice",)
    assert result.changed is False


def test_a_failing_chmod_still_returns_a_successful_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_chmod = os.chmod

    def failing_chmod(path, mode, *args, **kwargs):
        if str(path).endswith(AUTH_ENV_FILENAME):
            raise OSError(1, "Operation not permitted")
        return real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", failing_chmod)
    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.changed is True
    assert result.minted == ("alice",)
    assert result.missing == ()
    assert f"{PW_HASH_VAR_PREFIX}ALICE" in read_auth_env(tmp_path)


def test_purge_normalizes_crlf_input_but_keeps_line_content(tmp_path: Path) -> None:
    (tmp_path / AUTH_ENV_FILENAME).write_bytes(
        b"# header\r\n"
        b"OSPREY_AUTH_PW_HASH_ALICE=scrypt.16384.8.1.AAAA.AAAB\r\n"
        b"OSPREY_AUTH_PW_HASH_BOB=scrypt.16384.8.1.AAAA.AAAC\r\n"
    )

    assert purge_auth_credentials("alice", tmp_path) is True

    text = (tmp_path / AUTH_ENV_FILENAME).read_text()
    assert "ALICE" not in text
    assert "\r" not in text  # CRLF is normalized to LF on rewrite
    assert text == "# header\nOSPREY_AUTH_PW_HASH_BOB=scrypt.16384.8.1.AAAA.AAAC\n"


def test_purge_removes_only_the_named_users_entries(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())
    bob_hash = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}BOB"]

    changed = purge_auth_credentials("alice", tmp_path)

    assert changed is True
    stored = read_auth_env(tmp_path)
    assert f"{PW_HASH_VAR_PREFIX}ALICE" not in stored
    assert stored[f"{PW_HASH_VAR_PREFIX}BOB"] == bob_hash


def test_purge_removes_a_hand_placed_plaintext_entry(tmp_path: Path) -> None:
    (tmp_path / AUTH_ENV_FILENAME).write_text(
        f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=hand-placed\n"
        f"export {PW_HASH_VAR_PREFIX}ALICE=scrypt.16384.8.1.AAAA.AAAB\n"
        "# keep me\n"
    )

    assert purge_auth_credentials("alice", tmp_path) is True

    text = (tmp_path / AUTH_ENV_FILENAME).read_text()
    assert "ALICE" not in text
    assert "# keep me" in text


def test_purge_preserves_mode_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())

    purge_auth_credentials("alice", tmp_path)

    assert file_mode(tmp_path / AUTH_ENV_FILENAME) == 0o600
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_a_link_planted_at_the_temporary_name_is_never_followed(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())
    victim = tmp_path / "victim"
    victim.write_text("untouched", encoding="utf-8")
    planted = tmp_path / f"{AUTH_ENV_FILENAME}.tmp"
    planted.symlink_to(victim)

    previous = os.umask(0o077)
    try:
        assert purge_auth_credentials("alice", tmp_path) is True
    finally:
        os.umask(previous)

    assert victim.read_text(encoding="utf-8") == "untouched"
    assert planted.is_symlink()
    assert not (tmp_path / AUTH_ENV_FILENAME).is_symlink()
    assert file_mode(tmp_path / AUTH_ENV_FILENAME) == 0o600
    assert f"{PW_HASH_VAR_PREFIX}ALICE" not in read_auth_env(tmp_path)


def test_purge_is_a_no_op_for_an_unknown_user(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())
    before = (tmp_path / AUTH_ENV_FILENAME).read_text()

    assert purge_auth_credentials("carol", tmp_path) is False
    assert (tmp_path / AUTH_ENV_FILENAME).read_text() == before


def test_purge_is_a_no_op_when_env_auth_is_absent(tmp_path: Path) -> None:
    assert purge_auth_credentials("alice", tmp_path) is False
    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


def test_purge_uses_the_same_suffix_mapping_as_provisioning(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice-b"], tmp_path, echo=Echo())
    assert f"{PW_HASH_VAR_PREFIX}ALICE_B" in read_auth_env(tmp_path)

    assert purge_auth_credentials("alice-b", tmp_path) is True
    assert read_auth_env(tmp_path) == {}


def test_readded_user_gets_a_fresh_credential_after_purge(tmp_path: Path) -> None:
    echo = Echo()
    ensure_auth_credentials(["alice"], tmp_path, echo=echo)
    old_password = next(line for line in echo.lines if "'alice'" in line).rsplit(": ", 1)[1]

    purge_auth_credentials("alice", tmp_path)
    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert not verify_password(old_password, stored)


# --- Session/state signing secrets (task 4.2) --------------------------------


def test_secrets_are_minted_into_env_auth(tmp_path: Path) -> None:
    result = ensure_auth_session_secrets(tmp_path)

    assert result.minted == (SESSION_SECRET_VAR, STATE_SECRET_VAR)
    assert result.preexisting == ()
    assert result.missing == ()
    assert result.changed is True

    stored = read_auth_env(tmp_path)
    # token_urlsafe(32) — 256 bits, the shared service-token recipe.
    assert len(stored[SESSION_SECRET_VAR]) >= 40
    assert stored[SESSION_SECRET_VAR] != stored[STATE_SECRET_VAR]


def test_secret_minting_creates_env_auth_0600(tmp_path: Path) -> None:
    ensure_auth_session_secrets(tmp_path)

    assert file_mode(tmp_path / AUTH_ENV_FILENAME) == 0o600


def test_secrets_are_idempotent_and_report_no_change(tmp_path: Path) -> None:
    ensure_auth_session_secrets(tmp_path)
    before = (tmp_path / AUTH_ENV_FILENAME).read_text()

    result = ensure_auth_session_secrets(tmp_path)

    # Re-minting would invalidate every live session.
    assert result.changed is False
    assert result.minted == ()
    assert result.preexisting == (SESSION_SECRET_VAR, STATE_SECRET_VAR)
    assert (tmp_path / AUTH_ENV_FILENAME).read_text() == before


def test_an_existing_secret_is_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / AUTH_ENV_FILENAME).write_text(f"{SESSION_SECRET_VAR}=operator-chosen-secret\n")

    result = ensure_auth_session_secrets(tmp_path)

    assert result.preexisting == (SESSION_SECRET_VAR,)
    assert result.minted == (STATE_SECRET_VAR,)
    assert read_auth_env(tmp_path)[SESSION_SECRET_VAR] == "operator-chosen-secret"


@pytest.mark.parametrize("empty_value", ["", "   "])
def test_an_empty_secret_is_re_minted(tmp_path: Path, empty_value: str) -> None:
    # The sidecar strips and rejects an empty value as missing configuration
    # and answers every request with 503, so preserving it would keep the whole
    # deployment locked out.
    (tmp_path / AUTH_ENV_FILENAME).write_text(f'{SESSION_SECRET_VAR}="{empty_value}"\n')

    result = ensure_auth_session_secrets(tmp_path)

    assert SESSION_SECRET_VAR in result.minted
    assert read_auth_env(tmp_path)[SESSION_SECRET_VAR].strip()


def test_secrets_never_reach_the_log(tmp_path: Path, caplog) -> None:
    with caplog.at_level("DEBUG"):
        ensure_auth_session_secrets(tmp_path)

    # The instrument works: variable names ARE logged.
    assert SESSION_SECRET_VAR in caplog.text
    stored = read_auth_env(tmp_path)
    assert stored[SESSION_SECRET_VAR] not in caplog.text
    assert stored[STATE_SECRET_VAR] not in caplog.text


def test_secrets_coexist_with_password_hashes_in_one_file(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice"], tmp_path, echo=Echo())
    secrets_result = ensure_auth_session_secrets(tmp_path)

    assert secrets_result.changed is True
    stored = read_auth_env(tmp_path)
    assert stored[f"{PW_HASH_VAR_PREFIX}ALICE"].startswith(f"{SCHEME}{FIELD_SEP}")
    assert stored[SESSION_SECRET_VAR]
    # Order-independent: minting secrets first must not disturb the hashes.
    assert ensure_auth_credentials(["alice"], tmp_path, echo=Echo()).changed is False


def test_secret_minting_is_not_wired_through_service_token_vars() -> None:
    # _SERVICE_TOKEN_VARS only mints for members of `deployed_services`, which
    # no web-terminal-stack service ever is — an entry there would silently
    # mint nothing.
    from osprey.deployment.container_lifecycle import _SERVICE_TOKEN_VARS

    declared = {var for vars_ in _SERVICE_TOKEN_VARS.values() for var in vars_}
    assert SESSION_SECRET_VAR not in declared
    assert STATE_SECRET_VAR not in declared


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_unwritable_env_auth_reports_missing_secrets_without_raising(tmp_path: Path) -> None:
    env_auth = tmp_path / AUTH_ENV_FILENAME
    env_auth.write_text("# pre-existing\n")
    env_auth.chmod(0o400)
    try:
        result = ensure_auth_session_secrets(tmp_path)
    finally:
        env_auth.chmod(0o600)

    assert result.missing == (SESSION_SECRET_VAR, STATE_SECRET_VAR)
    assert result.minted == ()
    assert result.changed is False


def test_an_invalid_existing_secret_raises_without_echoing_the_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The validator is imported from service_tokens, so a constraint registered
    # for these vars later takes effect on this path with no further work.
    from osprey.deployment import service_tokens

    monkeypatch.setitem(service_tokens._VAR_VALIDATORS, SESSION_SECRET_VAR, str.isalnum)
    monkeypatch.setitem(
        service_tokens._VAR_VALIDATOR_DESCRIPTIONS, SESSION_SECRET_VAR, "must be alphanumeric"
    )
    (tmp_path / AUTH_ENV_FILENAME).write_text(f"{SESSION_SECRET_VAR}=not+alphanumeric/value\n")

    with pytest.raises(RuntimeError) as excinfo:
        ensure_auth_session_secrets(tmp_path)

    message = str(excinfo.value)
    assert SESSION_SECRET_VAR in message
    assert "must be alphanumeric" in message
    assert "not+alphanumeric/value" not in message


# =============================================================================
# set_auth_password: rotation (osprey users passwd)
# =============================================================================


def _hash_lines(project_root: Path, user_suffix: str) -> list[str]:
    """Every raw line in .env.auth assigning that user's hash variable."""
    text = (project_root / AUTH_ENV_FILENAME).read_text(encoding="utf-8")
    var = f"{PW_HASH_VAR_PREFIX}{user_suffix}="
    return [line for line in text.splitlines() if line.startswith(var)]


def test_set_auth_password_stores_a_hash_that_verifies(tmp_path: Path) -> None:
    assert set_auth_password("alice", "new-password", tmp_path) == tmp_path / AUTH_ENV_FILENAME

    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert verify_password("new-password", stored)


def test_set_auth_password_replaces_rather_than_appends(tmp_path: Path) -> None:
    """The rotated file holds ONE entry for the user, not a new one after the old.

    Appending would also "work" — the parser takes the last assignment — but the
    superseded hash would stay readable in the file, and the file's correctness
    would rest on parse order rather than on its content.
    """
    set_auth_password("alice", "first-password", tmp_path)
    first = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]

    set_auth_password("alice", "second-password", tmp_path)

    assert len(_hash_lines(tmp_path, "ALICE")) == 1
    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert stored != first
    assert first not in (tmp_path / AUTH_ENV_FILENAME).read_text(encoding="utf-8")


def test_set_auth_password_does_not_accumulate_across_repeated_rotations(tmp_path: Path) -> None:
    for password in ("one", "two", "three", "four"):
        set_auth_password("alice", password, tmp_path)

    assert len(_hash_lines(tmp_path, "ALICE")) == 1
    assert verify_password("four", read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"])


def test_set_auth_password_does_not_accumulate_headers(tmp_path: Path) -> None:
    """The file does not grow at all across rotations — not by entries, and not
    by orphaned header comments either.

    An append-style write emitted a fresh `# Auto-generated ...` header on every
    rotation, so a facility rotating on a schedule accumulated one comment line
    per rotation, each above nothing. The hash count stayed correct, which is
    why this needs its own pin.
    """
    set_auth_password("alice", "first", tmp_path)
    after_first = (tmp_path / AUTH_ENV_FILENAME).read_text(encoding="utf-8")

    for password in ("second", "third", "fourth", "fifth"):
        set_auth_password("alice", password, tmp_path)

    text = (tmp_path / AUTH_ENV_FILENAME).read_text(encoding="utf-8")
    assert text.count(_HASH_HEADER) == 1
    # Same shape, same line count — only the hash value differs.
    assert len(text.splitlines()) == len(after_first.splitlines())


def test_set_auth_password_rotation_moves_no_other_line(tmp_path: Path) -> None:
    """Substituted IN PLACE: every line except the user's own is byte-identical
    and in the same position, so a rotation cannot reorder or drop a neighbour's
    credential."""
    ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())
    ensure_auth_session_secrets(tmp_path)
    before = (tmp_path / AUTH_ENV_FILENAME).read_text(encoding="utf-8").splitlines()

    set_auth_password("alice", "alices-new-password", tmp_path)

    after = (tmp_path / AUTH_ENV_FILENAME).read_text(encoding="utf-8").splitlines()
    assert len(after) == len(before)
    differing = [i for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert len(differing) == 1
    assert after[differing[0]].startswith(f"{PW_HASH_VAR_PREFIX}ALICE=")


def test_set_auth_password_only_the_old_password_stops_working(tmp_path: Path) -> None:
    set_auth_password("alice", "old-password", tmp_path)
    set_auth_password("alice", "new-password", tmp_path)

    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert verify_password("new-password", stored)
    assert not verify_password("old-password", stored)


def test_set_auth_password_changes_the_generation_tag(tmp_path: Path) -> None:
    """The tag is what ends the user's live sessions.

    A session cookie carries the generation tag of the hash it was issued
    against, so a rotation that left the tag unchanged would leave every
    pre-rotation session valid — the opposite of what rotating a password means.
    """
    set_auth_password("alice", "old-password", tmp_path)
    before = generation_tag(read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"])

    set_auth_password("alice", "new-password", tmp_path)
    after = generation_tag(read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"])

    assert before != after


def test_set_auth_password_leaves_other_users_untouched(tmp_path: Path) -> None:
    ensure_auth_credentials(["alice", "bob"], tmp_path, echo=Echo())
    bobs_hash = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}BOB"]

    set_auth_password("alice", "alices-new-password", tmp_path)

    assert read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}BOB"] == bobs_hash
    assert len(_hash_lines(tmp_path, "BOB")) == 1


def test_set_auth_password_preserves_the_signing_secrets(tmp_path: Path) -> None:
    """Rotating one password must not invalidate every OTHER user's session,
    which is what dropping the session secret would do."""
    ensure_auth_session_secrets(tmp_path)
    before = read_auth_env(tmp_path)[SESSION_SECRET_VAR]

    set_auth_password("alice", "alices-password", tmp_path)

    assert read_auth_env(tmp_path)[SESSION_SECRET_VAR] == before


def test_set_auth_password_creates_the_file_0600_when_absent(tmp_path: Path) -> None:
    assert not (tmp_path / AUTH_ENV_FILENAME).exists()

    set_auth_password("alice", "alices-password", tmp_path)

    assert file_mode(tmp_path / AUTH_ENV_FILENAME) == 0o600


def test_set_auth_password_tightens_a_loose_mode(tmp_path: Path) -> None:
    env_auth = tmp_path / AUTH_ENV_FILENAME
    env_auth.write_text(f"{PW_HASH_VAR_PREFIX}ALICE=stale\n")
    env_auth.chmod(0o644)

    set_auth_password("alice", "alices-password", tmp_path)

    assert file_mode(env_auth) == 0o600


def test_set_auth_password_never_writes_the_cleartext(tmp_path: Path) -> None:
    set_auth_password("alice", "unmistakable-cleartext", tmp_path)

    assert "unmistakable-cleartext" not in (tmp_path / AUTH_ENV_FILENAME).read_text(
        encoding="utf-8"
    )


def test_set_auth_password_never_logs_the_cleartext(tmp_path: Path, caplog) -> None:
    with caplog.at_level("DEBUG"):
        set_auth_password("alice", "unmistakable-cleartext", tmp_path)

    assert "unmistakable-cleartext" not in caplog.text
    # Nor the hash it produced — a hash identifies a credential generation.
    assert read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"] not in caplog.text


def test_set_auth_password_strips_surrounding_whitespace(tmp_path: Path) -> None:
    """Same treatment the `.env` plaintext path gives, so a password set either
    way behaves identically at the login prompt."""
    set_auth_password("alice", "  padded-password\n", tmp_path)

    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert verify_password("padded-password", stored)


@pytest.mark.parametrize("password", ["", "   ", "\n\t "])
def test_set_auth_password_rejects_an_empty_password(tmp_path: Path, password: str) -> None:
    with pytest.raises(ValueError, match="empty password"):
        set_auth_password("alice", password, tmp_path)

    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


def test_set_auth_password_rejects_a_username_outside_the_charset(tmp_path: Path) -> None:
    """The same hard gate `ensure_auth_credentials` applies — a name that is not
    a legal nginx location key/URL segment can never be authorized."""
    with pytest.raises(RuntimeError, match="does not match"):
        set_auth_password("alice&bob", "some-password", tmp_path)

    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_set_auth_password_raises_on_a_write_failure(tmp_path: Path) -> None:
    """A DELIBERATE divergence from this module's reported-not-raised contract.

    `ensure_*` reports through `missing` because a fail-closed deploy gate
    downstream owns the abort. Nothing owns this one — it is reached from an
    interactive command — so an operator who was just prompted for a password
    must never be told it took effect when the file could not be written.
    """
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / AUTH_ENV_FILENAME).write_text(f"{PW_HASH_VAR_PREFIX}ALICE=established\n")
    project_root.chmod(0o500)
    try:
        with pytest.raises(RuntimeError, match="NOT changed"):
            set_auth_password("alice", "new-password", project_root)
    finally:
        project_root.chmod(0o700)

    # Fail-closed: whatever survives, it is not the credential the operator was
    # told is now in force.
    stored = read_auth_env(project_root).get(f"{PW_HASH_VAR_PREFIX}ALICE", "")
    assert not verify_password("new-password", stored) or stored == ""


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_set_auth_password_write_failure_never_names_the_password(tmp_path: Path) -> None:
    """The raise carries the path and the username — never the cleartext, which
    would otherwise reach a traceback, a log, or a bug report."""
    project_root = tmp_path / "project"
    project_root.mkdir()
    (project_root / AUTH_ENV_FILENAME).write_text(f"{PW_HASH_VAR_PREFIX}ALICE=established\n")
    project_root.chmod(0o500)
    try:
        with pytest.raises(RuntimeError) as exc_info:
            set_auth_password("alice", "unmistakable-cleartext", project_root)
    finally:
        project_root.chmod(0o700)

    assert "unmistakable-cleartext" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# The roster entry's `password:`: the one place a published password is declared
# ---------------------------------------------------------------------------


def write_profile(root: Path, users: str, *, extra: str = "") -> None:
    """A deployment repo whose profile carries the roster entries in ``users``."""
    (root / "profile.yml").write_text(
        "name: demo\n"
        "config:\n"
        "  modules.web_terminals:\n"
        "    enabled: true\n"
        "    auth: {method: password}\n"
        "    users:\n" + users + extra
    )


def write_seeded_repo(root: Path, published: str, in_env: str | None = None) -> None:
    """A repo whose roster publishes alice's password, with an optional ``.env`` override."""
    write_profile(root, f"      - {{name: alice, index: 0, password: {published}}}\n")
    if in_env is not None:
        (root / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE={in_env}\n")


def test_published_passwords_reads_the_roster_entries(tmp_path: Path) -> None:
    write_profile(
        tmp_path,
        "      - {name: alice, index: 0, password: alice}\n"
        "      - {name: bob, index: 1}\n"
        "      - {name: carol, index: 2, password: '  padded  '}\n",
    )

    assert published_passwords(tmp_path) == {"alice": "alice", "carol": "padded"}


@pytest.mark.parametrize("value", ["1234", "true", "''", "'   '", "[a, b]", "null"])
def test_published_passwords_skips_a_value_that_is_not_a_usable_string(
    tmp_path: Path, value: str
) -> None:
    """YAML reads `1234` as a number; hashing its text would be a password nobody typed."""
    write_profile(tmp_path, f"      - {{name: alice, index: 0, password: {value}}}\n")

    assert published_passwords(tmp_path) == {}


def test_published_passwords_reads_the_dotted_users_key(tmp_path: Path) -> None:
    (tmp_path / "profile.yml").write_text(
        "config:\n  modules.web_terminals.users:\n    - {name: alice, index: 0, password: alice}\n"
    )

    assert published_passwords(tmp_path) == {"alice": "alice"}


def test_published_passwords_ignores_env_defaults(tmp_path: Path) -> None:
    """The retired home publishes nothing: the roster entry is the one place."""
    write_profile(
        tmp_path,
        "      - {name: alice, index: 0}\n",
        extra=f"env:\n  defaults:\n    {PW_PLAINTEXT_VAR_PREFIX}ALICE: alice\n",
    )

    assert published_passwords(tmp_path) == {}


def test_published_passwords_follows_the_host_variant(tmp_path: Path) -> None:
    """The profile is read as this host builds it: a variant's roster entries
    join the tracked ones, exactly as they do in the build."""
    write_seeded_repo(tmp_path, "alice")
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "site.yml").write_text(
        "config:\n"
        "  modules.web_terminals:\n"
        "    users:\n"
        "      - {name: dana, index: 0, password: dana}\n"
    )
    (tmp_path / ".env.variant").write_text("OSPREY_PROFILE_VARIANT=site\n")

    assert published_passwords(tmp_path) == {"alice": "alice", "dana": "dana"}


@pytest.mark.parametrize(
    "profile",
    [
        pytest.param(None, id="absent"),
        pytest.param("config:\n  modules.web_terminals:\n  bad: [\n", id="unparseable"),
        pytest.param("- just\n- a list\n", id="not-a-mapping"),
        pytest.param("config: 3\n", id="config-not-a-mapping"),
    ],
)
def test_a_profile_that_cannot_be_read_publishes_nothing(
    tmp_path: Path, profile: str | None
) -> None:
    """Advisory: a start of the built stack must not fail on a profile mid-edit."""
    if profile is not None:
        (tmp_path / "profile.yml").write_text(profile)

    assert published_passwords(tmp_path) == {}
    assert seeded_logins_report(tmp_path, ["alice"]) == SeededLoginsReport()
    assert seeded_password_users(tmp_path, ["alice"]) == ()


# ---------------------------------------------------------------------------
# ensure_auth_credentials: where the roster password sits in the precedence
# ---------------------------------------------------------------------------


def test_the_roster_password_is_hashed_in_for_a_user_with_no_credential(tmp_path: Path) -> None:
    write_seeded_repo(tmp_path, "alice")
    echo = Echo()

    result = ensure_auth_credentials(["alice"], tmp_path, echo=echo)

    assert result.hashed_from_roster == ("alice",)
    assert result.minted == () and result.hashed_from_plaintext == ()
    assert result.changed
    assert verify_password("alice", read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"])
    # Nothing is echoed: the closing card is what prints a published password.
    assert echo.lines == []


def test_a_stored_hash_wins_over_the_roster_password(tmp_path: Path) -> None:
    """No silent password change: publishing or editing `password:` never touches a login."""
    write_seeded_repo(tmp_path, "alice")
    existing = hash_password("chosen-by-the-operator")
    (tmp_path / AUTH_ENV_FILENAME).write_text(f"{PW_HASH_VAR_PREFIX}ALICE={existing}\n")

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.preexisting == ("alice",)
    assert result.hashed_from_roster == ()
    assert not result.changed
    assert read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"] == existing


def test_a_private_env_password_wins_over_the_roster_password(tmp_path: Path) -> None:
    """`.env` is how an operator sets a real password without committing it."""
    write_seeded_repo(tmp_path, "alice", in_env="private-and-uncommitted")

    result = ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert result.hashed_from_plaintext == ("alice",)
    assert result.hashed_from_roster == ()
    stored = read_auth_env(tmp_path)[f"{PW_HASH_VAR_PREFIX}ALICE"]
    assert verify_password("private-and-uncommitted", stored)
    assert not verify_password("alice", stored)


def test_a_user_whose_entry_publishes_nothing_still_gets_a_minted_password(
    tmp_path: Path,
) -> None:
    write_profile(
        tmp_path,
        "      - {name: alice, index: 0, password: alice}\n      - {name: bob, index: 1}\n",
    )
    echo = Echo()

    result = ensure_auth_credentials(["alice", "bob"], tmp_path, echo=echo)

    assert result.hashed_from_roster == ("alice",)
    assert result.minted == ("bob",)
    assert any("'bob'" in line for line in echo.lines)
    assert not any("'alice'" in line for line in echo.lines)


def test_the_roster_password_never_reaches_the_log_or_any_file_but_its_hash(
    tmp_path: Path, caplog
) -> None:
    write_seeded_repo(tmp_path, "published-pw-7Q")

    with caplog.at_level(logging.DEBUG):
        ensure_auth_credentials(["alice"], tmp_path, echo=Echo())

    assert "published-pw-7Q" not in caplog.text
    for path in tmp_path.iterdir():
        if path.name != "profile.yml" and path.is_file():
            assert "published-pw-7Q" not in path.read_text(), path.name


def test_a_pre_roster_project_keeps_its_logins(tmp_path: Path) -> None:
    """Migration: a project made from an older demo, with the `.env` lines
    `osprey init` wrote then and the hashes an earlier deploy stored."""
    write_profile(
        tmp_path,
        "      - {name: alice, index: 0}\n      - {name: bob, index: 1}\n",
    )
    (tmp_path / ".env").write_text(
        f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=alice\n{PW_PLAINTEXT_VAR_PREFIX}BOB=bob\n"
    )
    rotated = hash_password("rotated-since")
    (tmp_path / AUTH_ENV_FILENAME).write_text(f"{PW_HASH_VAR_PREFIX}ALICE={rotated}\n")
    echo = Echo()

    result = ensure_auth_credentials(["alice", "bob"], tmp_path, echo=echo)

    # alice's stored hash is untouched; bob, never deployed, still gets the
    # password his `.env` line names rather than a random one.
    assert result.preexisting == ("alice",)
    assert result.hashed_from_plaintext == ("bob",)
    assert result.minted == ()
    stored = read_auth_env(tmp_path)
    assert stored[f"{PW_HASH_VAR_PREFIX}ALICE"] == rotated
    assert verify_password("bob", stored[f"{PW_HASH_VAR_PREFIX}BOB"])
    assert echo.lines == []


def test_a_login_password_under_env_defaults_is_refused_by_name() -> None:
    errors = retired_password_default_errors(
        {
            f"{PW_PLAINTEXT_VAR_PREFIX}BOB": "bob-published",
            f"{PW_PLAINTEXT_VAR_PREFIX}ALICE": "alice-published",
            "LOG_LEVEL": "info",
        }
    )

    assert len(errors) == 1
    assert f"{PW_PLAINTEXT_VAR_PREFIX}ALICE, {PW_PLAINTEXT_VAR_PREFIX}BOB" in errors[0]
    assert "`password:`" in errors[0]
    assert "Delete each from env.defaults" in errors[0]
    assert "revalidate" not in errors[0]
    # Names only: every refused build prints this.
    assert "alice-published" not in errors[0]
    assert "bob-published" not in errors[0]


@pytest.mark.parametrize(
    "defaults",
    [
        {},
        None,
        {"LOG_LEVEL": "info"},
        ["not", "a", "mapping"],
        # A hash is not a password, and `.env.auth` is where one lives.
        {f"{PW_HASH_VAR_PREFIX}ALICE": "scrypt.1.1.1.a.b"},
    ],
)
def test_env_defaults_without_a_login_password_are_not_refused(defaults) -> None:
    assert retired_password_default_errors(defaults) == []


# ---------------------------------------------------------------------------
# seeded_logins_report: the narrow case where a password may be printed
# ---------------------------------------------------------------------------


def _printable(root: Path, usernames: list[str]) -> list[tuple[str, str]]:
    return list(seeded_logins_report(root, usernames).printable)


@pytest.mark.parametrize(
    "in_env",
    [
        pytest.param(None, id="no-env-line"),
        pytest.param("alice", id="env-repeats-it"),
        # `ensure_auth_credentials` trims before hashing, so a padded value IS
        # the published one: the two readings have to agree.
        pytest.param("alice  ", id="whitespace-padded"),
    ],
)
def test_a_published_password_nothing_contradicts_is_named(
    tmp_path: Path, in_env: str | None
) -> None:
    write_seeded_repo(tmp_path, "alice", in_env)

    assert _printable(tmp_path, ["alice"]) == [("alice", "alice")]


def test_a_private_env_password_keeps_the_login_off_the_card(tmp_path: Path) -> None:
    """A different `.env` value outranks the published one at the next deploy,
    and it is the operator's own."""
    write_seeded_repo(tmp_path, "alice", "s3cret-for-the-control-room")

    report = seeded_logins_report(tmp_path, ["alice"])

    assert report == SeededLoginsReport()


def test_a_password_the_roster_never_published_is_not_named(tmp_path: Path) -> None:
    """A plaintext `.env` password with no roster password behind it is the
    operator's own, and stays unprinted."""
    write_profile(tmp_path, "      - {name: alice, index: 0}\n")
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=alice\n")

    assert _printable(tmp_path, ["alice"]) == []


def test_logins_come_back_in_roster_order(tmp_path: Path) -> None:
    write_profile(
        tmp_path,
        "      - {name: alice, index: 0, password: alice}\n"
        "      - {name: bob, index: 1, password: bob}\n",
    )

    assert _printable(tmp_path, ["bob", "alice"]) == [("bob", "bob"), ("alice", "alice")]


# ---------------------------------------------------------------------------
# seeded_password_users: the logins the login wall would accept a published
# password for
# ---------------------------------------------------------------------------


def _store_hash(root: Path, name: str, stored: str) -> None:
    """Write one user's stored hash into `.env.auth`."""
    (root / AUTH_ENV_FILENAME).write_text(f"{PW_HASH_VAR_PREFIX}{name.upper()}={stored}\n")


def test_seeded_password_users_names_a_published_password_nothing_has_hashed_yet(
    tmp_path: Path,
) -> None:
    """No hash yet: the next deploy hashes the roster entry's value."""
    write_seeded_repo(tmp_path, "alice")

    assert seeded_password_users(tmp_path, ["alice"]) == ("alice",)


def test_seeded_password_users_skips_a_login_a_private_env_password_will_set(
    tmp_path: Path,
) -> None:
    write_seeded_repo(tmp_path, "alice", "private-and-uncommitted")

    assert seeded_password_users(tmp_path, ["alice"]) == ()


def test_seeded_password_users_names_a_stored_hash_of_the_published_password(
    tmp_path: Path,
) -> None:
    """The stored hash decides alone, whatever `.env` says now."""
    write_seeded_repo(tmp_path, "alice", "private-and-uncommitted")
    _store_hash(tmp_path, "alice", hash_password("alice"))

    assert seeded_password_users(tmp_path, ["alice"]) == ("alice",)


def test_seeded_password_users_skips_a_rotated_hash(tmp_path: Path) -> None:
    """The stored hash is what the login wall checks; a rotated one refuses the published one."""
    write_seeded_repo(tmp_path, "alice")
    _store_hash(tmp_path, "alice", hash_password("chosen"))

    assert seeded_password_users(tmp_path, ["alice"]) == ()


def test_seeded_password_users_counts_a_shared_card_only_by_its_stored_hash(
    tmp_path: Path,
) -> None:
    """A shared card is never given a hash, so only a stored one can make it seeded."""
    write_seeded_repo(tmp_path, "alice")

    assert seeded_password_users(tmp_path, ["alice"], shared=frozenset({"alice"})) == ()

    _store_hash(tmp_path, "alice", hash_password("alice"))

    assert seeded_password_users(tmp_path, ["alice"], shared=frozenset({"alice"})) == ("alice",)


def test_seeded_password_users_skips_an_unevaluable_stored_hash(tmp_path: Path) -> None:
    """A hash nothing can verify refuses every password, the published one included."""
    write_seeded_repo(tmp_path, "alice")
    _store_hash(tmp_path, "alice", BROKEN_HASH)

    assert seeded_password_users(tmp_path, ["alice"]) == ()


def _write_older_demo(root: Path) -> None:
    """A project made from an older demo: no roster entry publishes a password."""
    write_profile(root, "      - {name: alice, index: 0}\n")


def test_seeded_password_users_counts_a_hash_of_the_username(tmp_path: Path) -> None:
    """The pair every demo shipped is known whatever the profile says today, and
    with or without the `.env` line it was hashed from."""
    _write_older_demo(tmp_path)
    _store_hash(tmp_path, "alice", hash_password("alice"))

    assert seeded_password_users(tmp_path, ["alice"]) == ("alice",)


def test_seeded_password_users_counts_the_username_still_in_env(tmp_path: Path) -> None:
    """No hash yet: the next deploy hashes the `.env` line an older `init` wrote."""
    _write_older_demo(tmp_path)
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=alice\n")

    assert seeded_password_users(tmp_path, ["alice"]) == ("alice",)


def test_seeded_password_users_clears_a_login_nothing_known_reaches(tmp_path: Path) -> None:
    """No hash, no `.env` line, nothing published: the login is minted."""
    _write_older_demo(tmp_path)

    assert seeded_password_users(tmp_path, ["alice"]) == ()


def test_seeded_password_users_clears_a_rotated_older_demo(tmp_path: Path) -> None:
    _write_older_demo(tmp_path)
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=alice\n")
    _store_hash(tmp_path, "alice", hash_password("chosen"))

    assert seeded_password_users(tmp_path, ["alice"]) == ()


def test_seeded_password_users_never_counts_a_shared_card_by_its_env_line(
    tmp_path: Path,
) -> None:
    _write_older_demo(tmp_path)
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=alice\n")

    assert seeded_password_users(tmp_path, ["alice"], shared=frozenset({"alice"})) == ()


@pytest.mark.parametrize("accepted", ["alice", "on-the-roster"])
def test_a_login_is_seeded_by_its_published_password_or_its_username(
    tmp_path: Path, accepted: str
) -> None:
    write_seeded_repo(tmp_path, "on-the-roster")
    _store_hash(tmp_path, "alice", hash_password(accepted))

    assert seeded_password_users(tmp_path, ["alice"]) == ("alice",)


def test_the_card_never_prints_a_password_the_roster_does_not_publish(tmp_path: Path) -> None:
    """The username pair refuses a start; only a published password is printed."""
    _write_older_demo(tmp_path)
    (tmp_path / ".env").write_text(f"{PW_PLAINTEXT_VAR_PREFIX}ALICE=alice\n")
    _store_hash(tmp_path, "alice", hash_password("alice"))

    assert seeded_logins_report(tmp_path, ["alice"]) == SeededLoginsReport()


def test_the_card_names_a_published_password_a_hash_of_the_username_refuses(
    tmp_path: Path,
) -> None:
    write_seeded_repo(tmp_path, "on-the-roster")
    _store_hash(tmp_path, "alice", hash_password("alice"))

    report = seeded_logins_report(tmp_path, ["alice"])

    assert report.printable == ()
    assert report.stale == ("alice",)


def test_seeded_password_users_keeps_roster_order(tmp_path: Path) -> None:
    write_profile(
        tmp_path,
        "      - {name: alice, index: 0, password: alice}\n"
        "      - {name: bob, index: 1, password: bob}\n",
    )

    assert seeded_password_users(tmp_path, ["bob", "alice"]) == ("bob", "alice")


# ---------------------------------------------------------------------------
# Per-user web-terminal secrets: minted into the deploy `.env`, not `.env.auth`.
# ---------------------------------------------------------------------------


def read_env(project_root: Path) -> dict[str, str]:
    return parse_dotenv_file(project_root / ENV_LOCAL_FILENAME)


def terminal_lines(project_root: Path) -> list[str]:
    """Every assignment line for a terminal secret, in file order."""
    text = (project_root / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")
    return [
        line
        for line in text.splitlines()
        if (dotenv_line_var(line) or "").startswith(TERMINAL_SECRET_VAR_PREFIX)
    ]


def test_a_secret_is_minted_for_every_roster_user(tmp_path: Path) -> None:
    result = ensure_terminal_secrets(tmp_path, ["alice", "bob"])

    assert result.minted == (
        f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",
        f"{TERMINAL_SECRET_VAR_PREFIX}BOB",
    )
    assert result.preexisting == ()
    assert result.missing == ()
    assert result.changed is True
    assert result.env_path == tmp_path / ENV_LOCAL_FILENAME

    stored = read_env(tmp_path)
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"]
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"]


def test_each_user_gets_a_DIFFERENT_secret(tmp_path: Path) -> None:
    """One secret per deployment would let a leak from one container be replayed
    against a neighbour's terminal — the isolation this whole file exists for."""
    ensure_terminal_secrets(tmp_path, ["alice", "bob"])

    stored = read_env(tmp_path)
    assert (
        stored[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"] != stored[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"]
    )


def test_secrets_land_under_the_deploy_minted_banner(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice"])

    text = (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")
    assert DEPLOY_MINTED_BANNER in text
    assert text.index(DEPLOY_MINTED_BANNER) < text.index(f"{TERMINAL_SECRET_VAR_PREFIX}ALICE")


def test_the_deploy_env_is_created_0600(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice"])

    assert file_mode(tmp_path / ENV_LOCAL_FILENAME) == 0o600


def test_terminal_secrets_are_never_written_to_env_auth(tmp_path: Path) -> None:
    """.env.auth is the file only the auth sidecar mounts; nginx and the user's
    own terminal both need this value, so it belongs in the deploy .env."""
    ensure_terminal_secrets(tmp_path, ["alice"])

    assert not (tmp_path / AUTH_ENV_FILENAME).exists()


def test_a_rerun_is_idempotent_and_reports_no_change(tmp_path: Path) -> None:
    first = ensure_terminal_secrets(tmp_path, ["alice"])
    before = read_env(tmp_path)

    second = ensure_terminal_secrets(tmp_path, ["alice"])

    assert first.minted == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    assert second.minted == ()
    assert second.preexisting == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    assert second.changed is False
    assert read_env(tmp_path) == before


def test_an_operators_own_secret_is_never_overwritten(tmp_path: Path) -> None:
    (tmp_path / ENV_LOCAL_FILENAME).write_text(
        f"{TERMINAL_SECRET_VAR_PREFIX}ALICE=set-by-hand\n", encoding="utf-8"
    )

    result = ensure_terminal_secrets(tmp_path, ["alice"])

    assert result.minted == ()
    assert read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"] == "set-by-hand"


@pytest.mark.parametrize("empty_value", ["", "   ", "\t"])
def test_an_empty_terminal_secret_is_re_minted(tmp_path: Path, empty_value: str) -> None:
    """A blank reads to the terminal as "no secret configured", which is the one
    state that must not survive: it is indistinguishable from an unguarded door."""
    (tmp_path / ENV_LOCAL_FILENAME).write_text(
        f"{TERMINAL_SECRET_VAR_PREFIX}ALICE={empty_value}\n", encoding="utf-8"
    )

    result = ensure_terminal_secrets(tmp_path, ["alice"])

    assert result.minted == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    assert read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"].strip()


def test_re_minting_leaves_exactly_one_assignment_behind(tmp_path: Path) -> None:
    """The blank line is removed rather than shadowed: a superseded assignment
    left in the file would still be the value a differently-ordered reader picks."""
    (tmp_path / ENV_LOCAL_FILENAME).write_text(
        f"{TERMINAL_SECRET_VAR_PREFIX}ALICE=\n", encoding="utf-8"
    )

    ensure_terminal_secrets(tmp_path, ["alice"])

    assert len(terminal_lines(tmp_path)) == 1


def test_re_minting_preserves_every_other_line(tmp_path: Path) -> None:
    (tmp_path / ENV_LOCAL_FILENAME).write_text(
        "# operator comment\n"
        "CBORG_API_KEY=llm-secret\n"
        f"{TERMINAL_SECRET_VAR_PREFIX}ALICE=\n"
        "OSPREY_AUTH_PW_BOB=hunter2\n",
        encoding="utf-8",
    )

    ensure_terminal_secrets(tmp_path, ["alice"])

    text = (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")
    assert "# operator comment" in text
    assert "CBORG_API_KEY=llm-secret" in text
    assert "OSPREY_AUTH_PW_BOB=hunter2" in text


def test_only_the_user_without_a_secret_is_appended(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice"])
    alice_before = read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"]

    result = ensure_terminal_secrets(tmp_path, ["alice", "bob"])

    assert result.minted == (f"{TERMINAL_SECRET_VAR_PREFIX}BOB",)
    assert result.preexisting == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    assert read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"] == alice_before


def test_a_user_listed_twice_gets_one_terminal_secret(tmp_path: Path) -> None:
    result = ensure_terminal_secrets(tmp_path, ["alice", "alice"])

    assert result.minted == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    assert len(terminal_lines(tmp_path)) == 1


def test_an_empty_roster_writes_nothing(tmp_path: Path) -> None:
    result = ensure_terminal_secrets(tmp_path, [])

    assert result == result.__class__(
        env_path=tmp_path / ENV_LOCAL_FILENAME,
        changed=False,
        minted=(),
        preexisting=(),
        missing=(),
    )
    assert not (tmp_path / ENV_LOCAL_FILENAME).exists()


def test_a_secret_never_reaches_the_log(tmp_path: Path, caplog) -> None:
    with caplog.at_level(logging.DEBUG):
        ensure_terminal_secrets(tmp_path, ["alice"])

    secret = read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"]
    assert secret not in caplog.text
    assert f"{TERMINAL_SECRET_VAR_PREFIX}ALICE" in caplog.text


def test_a_secret_in_the_process_env_does_not_suppress_minting(tmp_path: Path, monkeypatch) -> None:
    """Compose interpolates the compose file's ${...} from the deploy .env, so a
    value visible only to this process is not the one that would be in force."""
    monkeypatch.setenv(f"{TERMINAL_SECRET_VAR_PREFIX}ALICE", "from-the-shell")

    result = ensure_terminal_secrets(tmp_path, ["alice"])

    assert result.minted == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    assert read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"] != "from-the-shell"


@pytest.mark.parametrize("username", ["Alice", "alice.b", "al ice", "-alice", ""])
def test_an_invalid_username_charset_raises(tmp_path: Path, username: str) -> None:
    with pytest.raises(RuntimeError):
        ensure_terminal_secrets(tmp_path, [username])

    assert not (tmp_path / ENV_LOCAL_FILENAME).exists()


def test_a_terminal_secret_refusal_does_not_talk_about_auth_credentials(
    tmp_path: Path,
) -> None:
    """The mint runs in EVERY auth method, so its refusals reach operators who
    configured no authentication at all.

    This gate used to run only where credentials were being minted, and its
    message named those credentials. It now refuses `Alice` on a deployment with
    `auth.method: none`, where "auth credentials" describes a feature the
    operator never turned on and cannot go and look at.
    """
    with pytest.raises(RuntimeError) as excinfo:
        ensure_terminal_secrets(tmp_path, ["Alice"])

    message = str(excinfo.value)
    assert "web-terminal secrets" in message
    assert "auth credentials" not in message
    # It still says what is wrong and with which name.
    assert "'Alice'" in message


def test_an_auth_credential_refusal_still_names_the_credentials(tmp_path: Path) -> None:
    """The default wording is unchanged: the caller that IS minting auth
    credentials must keep saying so, or parametrizing the subject would have
    made every refusal vaguer instead of one of them more accurate."""
    from osprey.deployment.web_terminals.auth_credentials import ensure_auth_credentials

    with pytest.raises(RuntimeError) as excinfo:
        ensure_auth_credentials(["Alice"], tmp_path, echo=lambda _: None)

    assert "web-terminal auth credentials" in str(excinfo.value)


def test_a_suffix_collision_raises_naming_the_secret_variable(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError) as excinfo:
        ensure_terminal_secrets(tmp_path, ["alice-b", "alice_b"])

    message = str(excinfo.value)
    assert "'alice-b'" in message
    assert "'alice_b'" in message
    assert f"{TERMINAL_SECRET_VAR_PREFIX}ALICE_B" in message
    assert not (tmp_path / ENV_LOCAL_FILENAME).exists()


def test_a_dollar_bearing_secret_raises_without_echoing_the_value(tmp_path: Path) -> None:
    """compose truncates a `$`-bearing value on the way into a container, so nginx
    and the terminal would end up comparing two different strings."""
    (tmp_path / ENV_LOCAL_FILENAME).write_text(
        f"{TERMINAL_SECRET_VAR_PREFIX}ALICE=abc$def\n", encoding="utf-8"
    )

    with pytest.raises(RuntimeError) as excinfo:
        ensure_terminal_secrets(tmp_path, ["alice"])

    message = str(excinfo.value)
    assert f"{TERMINAL_SECRET_VAR_PREFIX}ALICE" in message
    assert "abc$def" not in message


@pytest.mark.skipif(running_as_root, reason="root ignores the read-only mode this test relies on")
def test_an_unwritable_root_reports_missing_without_raising(tmp_path: Path) -> None:
    project_root = tmp_path / "proj"
    project_root.mkdir()
    os.chmod(project_root, 0o500)
    try:
        result = ensure_terminal_secrets(project_root, ["alice"])
    finally:
        os.chmod(project_root, 0o700)

    assert result.missing == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    assert result.minted == ()
    assert result.changed is False


def test_purge_removes_only_the_named_users_secret(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice", "bob"])
    bob_before = read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"]

    assert purge_terminal_secret("alice", tmp_path) is True

    stored = read_env(tmp_path)
    assert f"{TERMINAL_SECRET_VAR_PREFIX}ALICE" not in stored
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"] == bob_before


def test_purge_leaves_unrelated_variables_and_comments_alone(tmp_path: Path) -> None:
    (tmp_path / ENV_LOCAL_FILENAME).write_text(
        f"# operator comment\nCBORG_API_KEY=llm-secret\n{TERMINAL_SECRET_VAR_PREFIX}ALICE=gone\n",
        encoding="utf-8",
    )

    purge_terminal_secret("alice", tmp_path)

    text = (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")
    assert text == "# operator comment\nCBORG_API_KEY=llm-secret\n"


def test_purge_uses_the_same_suffix_mapping_as_the_mint(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice-b"])

    assert purge_terminal_secret("alice-b", tmp_path) is True
    assert f"{TERMINAL_SECRET_VAR_PREFIX}ALICE_B" not in read_env(tmp_path)


def test_terminal_purge_is_a_no_op_for_an_unknown_user(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice"])
    before = (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")

    assert purge_terminal_secret("carol", tmp_path) is False
    assert (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8") == before


def test_purge_is_a_no_op_when_the_deploy_env_is_absent(tmp_path: Path) -> None:
    assert purge_terminal_secret("alice", tmp_path) is False
    assert not (tmp_path / ENV_LOCAL_FILENAME).exists()


def test_purge_leaves_no_temporary_file_and_keeps_the_mode(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice", "bob"])

    purge_terminal_secret("alice", tmp_path)

    assert file_mode(tmp_path / ENV_LOCAL_FILENAME) == 0o600
    assert [path.name for path in tmp_path.iterdir() if path.name != ENV_LOCAL_FILENAME] == [
        env_lock_path(tmp_path / ENV_LOCAL_FILENAME).name
    ]


def test_a_re_added_user_gets_a_fresh_secret_after_a_purge(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice"])
    original = read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"]
    purge_terminal_secret("alice", tmp_path)

    ensure_terminal_secrets(tmp_path, ["alice"])

    assert read_env(tmp_path)[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"] != original


def test_orphan_purge_removes_secrets_for_users_off_the_roster(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice", "bob", "carol"])

    removed = purge_orphan_terminal_secrets(tmp_path, ["alice"])

    assert removed == (
        f"{TERMINAL_SECRET_VAR_PREFIX}BOB",
        f"{TERMINAL_SECRET_VAR_PREFIX}CAROL",
    )
    assert list(read_env(tmp_path)) == [f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"]


def test_orphan_purge_keeps_every_non_terminal_variable(tmp_path: Path) -> None:
    (tmp_path / ENV_LOCAL_FILENAME).write_text(
        "CBORG_API_KEY=llm-secret\n"
        "OSPREY_AUTH_PW_BOB=hunter2\n"
        f"{TERMINAL_SECRET_VAR_PREFIX}BOB=stale\n",
        encoding="utf-8",
    )

    purge_orphan_terminal_secrets(tmp_path, ["alice"])

    stored = read_env(tmp_path)
    assert stored == {"CBORG_API_KEY": "llm-secret", "OSPREY_AUTH_PW_BOB": "hunter2"}


def test_orphan_purge_of_an_empty_roster_removes_every_terminal_secret(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice", "bob"])

    removed = purge_orphan_terminal_secrets(tmp_path, [])

    assert len(removed) == 2
    assert terminal_lines(tmp_path) == []


def test_orphan_purge_is_a_no_op_when_the_roster_is_intact(tmp_path: Path) -> None:
    ensure_terminal_secrets(tmp_path, ["alice", "bob"])
    before = (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8")

    assert purge_orphan_terminal_secrets(tmp_path, ["alice", "bob"]) == ()
    assert (tmp_path / ENV_LOCAL_FILENAME).read_text(encoding="utf-8") == before


def test_orphan_purge_is_a_no_op_when_the_deploy_env_is_absent(tmp_path: Path) -> None:
    assert purge_orphan_terminal_secrets(tmp_path, ["alice"]) == ()
    assert not (tmp_path / ENV_LOCAL_FILENAME).exists()


def test_a_re_mint_is_one_critical_section_a_concurrent_append_waits_for(tmp_path: Path) -> None:
    """The deploy .env is written by several unrelated writers — `osprey up`
    persisting a service token, `osprey build` writing derived keys — all of
    which take the sibling <name>.lock. Re-minting reads, filters and replaces
    the whole file, so it must hold that same lock across BOTH steps: an append
    committed between an unlocked read and its replace would be discarded.

    Proven by mutual exclusion rather than by a race: while this frame holds the
    lock, a second thread's locked append cannot complete, and both writes
    survive once it does.
    """
    env_path = tmp_path / ENV_LOCAL_FILENAME
    env_path.write_text(f"{TERMINAL_SECRET_VAR_PREFIX}ALICE=\n", encoding="utf-8")
    finished = threading.Event()

    def _concurrent_append() -> None:
        append_profile_env(env_path, {"CONCURRENT_WRITER": "kept"})
        finished.set()

    with env_file_lock(env_path):
        worker = threading.Thread(target=_concurrent_append, daemon=True)
        worker.start()
        assert not finished.wait(timeout=0.3)
        # Nested inside the lock this frame already holds: the mint takes it
        # again and must find it held rather than deadlocking on itself.
        result = ensure_terminal_secrets(tmp_path, ["alice"])

    worker.join(timeout=10)
    assert finished.is_set()

    assert result.minted == (f"{TERMINAL_SECRET_VAR_PREFIX}ALICE",)
    stored = read_env(tmp_path)
    assert stored["CONCURRENT_WRITER"] == "kept"
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}ALICE"].strip()


def test_a_purge_holds_the_lock_a_concurrent_append_must_wait_for(tmp_path: Path) -> None:
    """Same rewrite, same hazard: a purge that filtered an unlocked read would
    drop whatever another process appended in the meantime."""
    ensure_terminal_secrets(tmp_path, ["alice", "bob"])
    env_path = tmp_path / ENV_LOCAL_FILENAME
    finished = threading.Event()

    def _concurrent_append() -> None:
        append_profile_env(env_path, {"CONCURRENT_WRITER": "kept"})
        finished.set()

    with env_file_lock(env_path):
        worker = threading.Thread(target=_concurrent_append, daemon=True)
        worker.start()
        assert not finished.wait(timeout=0.3)
        assert purge_terminal_secret("alice", tmp_path) is True

    worker.join(timeout=10)
    assert finished.is_set()

    stored = read_env(tmp_path)
    assert stored["CONCURRENT_WRITER"] == "kept"
    assert f"{TERMINAL_SECRET_VAR_PREFIX}ALICE" not in stored
    assert stored[f"{TERMINAL_SECRET_VAR_PREFIX}BOB"]


def test_a_published_password_confirmed_by_the_deployed_hash_is_named(tmp_path: Path) -> None:
    """A stored hash made from the published password keeps the login printable:
    verification is a gate, not a blanket suppression."""
    write_seeded_repo(tmp_path, "alice")
    _store_hash(tmp_path, "alice", hash_password("alice"))

    assert _printable(tmp_path, ["alice"]) == [("alice", "alice")]


def test_the_report_names_a_login_the_deployed_hash_contradicts_as_stale(tmp_path: Path) -> None:
    """The profile still publishes a password, but `.env.auth` holds a hash made
    from something else (a rotation, or an older deploy's random mint). Printing
    "alice / alice" then is a lie the operator debugs at the login wall, and the
    card needs the name to say why the login is missing."""
    write_seeded_repo(tmp_path, "alice")
    _store_hash(tmp_path, "alice", hash_password("minted-by-an-older-deploy"))

    report = seeded_logins_report(tmp_path, ["alice"])

    assert report.printable == ()
    assert report.stale == ("alice",)


def test_an_unevaluable_hash_demotes_a_seeded_login_to_stale(tmp_path: Path) -> None:
    """A hash the login service cannot read will refuse the published password
    too, so the card must not print it."""
    write_seeded_repo(tmp_path, "alice")
    _store_hash(tmp_path, "alice", BROKEN_HASH)

    report = seeded_logins_report(tmp_path, ["alice"])

    assert report.printable == ()
    assert report.stale == ("alice",)


def test_an_unreadable_env_auth_stays_advisory(tmp_path: Path) -> None:
    """A malformed `.env.auth` must not fail the closing card; the login is
    printed exactly as it is when no hash exists."""
    write_seeded_repo(tmp_path, "alice")
    (tmp_path / AUTH_ENV_FILENAME).write_bytes(b"\xff\xfe not a dotenv file")

    assert _printable(tmp_path, ["alice"]) == [("alice", "alice")]


# ---------------------------------------------------------------------------
# Advisory dotenv reads: absent and unreadable both read as empty
# ---------------------------------------------------------------------------


def test_an_unreadable_env_overrides_nothing(tmp_path: Path) -> None:
    """An unreadable `.env` sets no private password, so the published one stands."""
    # Arrange
    write_seeded_repo(tmp_path, "alice")
    (tmp_path / ".env").write_bytes(_UNREADABLE_DOTENV)

    # Act
    report = seeded_logins_report(tmp_path, ["alice"])
    users = seeded_password_users(tmp_path, ["alice"])

    # Assert
    assert report.printable == (("alice", "alice"),)
    assert users == ("alice",)


def test_seeded_password_users_reads_an_unreadable_env_auth_as_holding_no_hashes(
    tmp_path: Path,
) -> None:
    """With no hash to contradict it, the published password decides."""
    # Arrange
    write_seeded_repo(tmp_path, "alice")
    (tmp_path / AUTH_ENV_FILENAME).write_bytes(_UNREADABLE_DOTENV)

    # Act
    users = seeded_password_users(tmp_path, ["alice"])

    # Assert
    assert users == ("alice",)


def test_advisory_dotenv_parses_a_readable_file(tmp_path: Path) -> None:
    """A readable file reads as its variables."""
    # Arrange
    path = tmp_path / ".env"
    path.write_text("A=1\nB=two\n")

    # Act
    values = _advisory_dotenv(path, "Seeded logins skipped")

    # Assert
    assert values == {"A": "1", "B": "two"}


def test_advisory_dotenv_reads_an_absent_file_as_empty(tmp_path: Path) -> None:
    """An absent file holds no variables."""
    # Act
    values = _advisory_dotenv(tmp_path / ".env", "Seeded logins skipped")

    # Assert
    assert values == {}


def test_advisory_dotenv_reads_an_unreadable_file_as_empty_in_the_callers_words(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An unreadable file holds no variables, and the debug line carries the
    caller's words."""
    # Arrange
    path = tmp_path / ".env"
    path.write_bytes(_UNREADABLE_DOTENV)

    # Act
    with caplog.at_level(logging.DEBUG):
        values = _advisory_dotenv(path, "Seeded logins skipped")

    # Assert
    assert values == {}
    assert "Seeded logins skipped: " in caplog.text
