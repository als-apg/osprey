"""Speech-to-text for the Simple-view chat's microphone.

The browser records a short clip while the operator talks and posts it here;
this module turns it into text with a locally run Whisper model (OpenAI's
open-source speech recognition, MIT licence). The text goes back to the chat's
input box for the operator to review and send: nothing transcribed here is
ever acted on directly.

Optional by design. Whisper (and the PyTorch it runs on) is the ``voice``
extra, not one of Osprey's base dependencies; it reads audio through the
``ffmpeg`` command-line tool; and the model file must already be on the
server, because a control-room network may have no route to the internet. When
any of the three is missing, :func:`status` says why and the chat hides its
mic button.

Memory. A loaded model and PyTorch hold over a gigabyte, and a host can run one
``osprey web`` process per user. So the model never loads in this process: it
loads in one worker process (:class:`Transcriber`) on the first clip, and the
worker exits after ``web.voice.idle_minutes`` without a clip, which returns
all of that memory. A user who does not talk pays nothing. The worker also
caps PyTorch's threads (``web.voice.threads``), so one transcription does not
take every core of a shared host.

Privacy: a clip exists only as a temporary file for the length of one
transcription and is deleted straight after, whatever happens. No audio is
kept.

Accuracy: Whisper can produce text that was never spoken, mostly from silence
or noise. Segments it judges probably silent are dropped, decoding is greedy
(temperature 0) and does not carry earlier text forward, which keeps that
rare; the operator's review before sending is the real safeguard.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import multiprocessing
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from osprey.utils.config_paths import resolve_config_relative_path

logger = logging.getLogger(__name__)

#: The Whisper model used when ``web.voice.model`` is unset: English-only.
#: Tested against ``base.en`` at a console: about a second slower per clip on
#: a CPU, but clearly better with background noise and with the operator
#: leaning back or facing away. Set ``web.voice.model: base.en`` for speed.
DEFAULT_MODEL = "small.en"

#: Whisper's names whose file is not ``<name>.pt`` (``whisper._MODELS``).
#: Spelled here so that :func:`status` can find the file without importing
#: Whisper, which imports PyTorch.
_MODEL_FILE_ALIASES = {"large": "large-v3", "turbo": "large-v3-turbo"}

#: The ways of talking to the chat that ``web.voice.inputs`` may list:
#: ``button`` holds the mic icon, ``key`` holds a keyboard key, ``mic`` toggles
#: listening for a push-to-talk microphone whose button gates the sound. An
#: empty list is no voice input. The browser takes the list as given here.
VOICE_INPUTS = ("button", "key", "mic")
DEFAULT_INPUTS = ("button",)

#: The key held to talk with the ``key`` input (``web.voice.key``): modifiers
#: and a key joined by ``+``, parsed by the browser. Ctrl+Space is not the
#: default because macOS, Windows IMEs and IBus take it for switching input.
DEFAULT_KEY = "Ctrl+Shift+Space"

#: PyTorch threads for one transcription (``web.voice.threads``).
DEFAULT_THREADS = 4

#: Minutes without a clip after which the worker exits (``web.voice.idle_minutes``).
DEFAULT_IDLE_MINUTES = 10.0

#: Segments Whisper rates at least this likely to be silence are dropped.
NO_SPEECH_DROP = 0.6

#: The longest clip accepted, in bytes (compressed browser audio; roughly two
#: minutes of speech).
MAX_CLIP_BYTES = 2 * 1024 * 1024

#: Clips one process takes at once (transcribing or waiting); more is busy.
MAX_PENDING = 3


def _default_model_dir() -> Path:
    """Where Whisper keeps downloaded models when told nothing else."""
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(cache) / "whisper"


@dataclass(frozen=True)
class VoiceSettings:
    """How the chat offers voice input and how it transcribes (``web.voice``)."""

    inputs: tuple[str, ...] = DEFAULT_INPUTS
    key: str = DEFAULT_KEY
    model: str = DEFAULT_MODEL
    model_dir: Path = field(default_factory=_default_model_dir)
    threads: int = DEFAULT_THREADS
    idle_minutes: float = DEFAULT_IDLE_MINUTES

    def model_file(self) -> Path:
        """The model's checkpoint: ``<model>.pt`` in ``model_dir``, the file
        Whisper keeps for that name (a site's own model goes there too)."""
        return self.model_dir / f"{_MODEL_FILE_ALIASES.get(self.model, self.model)}.pt"


def _voice_inputs(raw: Any) -> tuple[str, ...]:
    """The inputs a ``web.voice.inputs`` value switches on.

    Unknown entries warn and are dropped; ``button`` gives way to ``mic``,
    since both use the icon. A missing or malformed value, or a list with
    nothing usable in it, is the default; an empty list is no voice input.
    """
    if raw is None:
        return DEFAULT_INPUTS
    if not isinstance(raw, list):
        logger.warning(
            "web.voice.inputs must be a list such as [button, key]; using %s",
            list(DEFAULT_INPUTS),
        )
        return DEFAULT_INPUTS
    if not raw:
        return ()
    wanted = [str(entry).strip().lower() for entry in raw]
    unknown = [entry for entry in wanted if entry not in VOICE_INPUTS]
    if unknown:
        logger.warning(
            "web.voice.inputs: ignoring %s (known: %s)", unknown, ", ".join(VOICE_INPUTS)
        )
    inputs = tuple(kind for kind in VOICE_INPUTS if kind in wanted)
    if not inputs:
        return DEFAULT_INPUTS
    if "button" in inputs and "mic" in inputs:
        logger.warning("web.voice.inputs: button and mic both use the mic icon; using mic")
        inputs = tuple(kind for kind in inputs if kind != "button")
    return inputs


def _number(voice: dict[str, Any], key: str, default: float, minimum: float) -> float:
    """``web.voice.<key>`` as a number of at least *minimum*, else *default* (warned)."""
    raw = voice.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int | float) or raw < minimum:
        logger.warning("web.voice.%s must be a number >= %s; using %s", key, minimum, default)
        return default
    return raw


def _model(raw: Any) -> str:
    """``web.voice.model``: a model name; a path warns and gives the default,
    since the file belongs in ``web.voice.model_dir``."""
    name = str(raw or "").strip()
    if not name:
        return DEFAULT_MODEL
    if "/" in name or os.sep in name or name.endswith(".pt"):
        logger.warning(
            "web.voice.model is a model name; put %s in web.voice.model_dir. Using %s",
            name,
            DEFAULT_MODEL,
        )
        return DEFAULT_MODEL
    return name


def voice_settings() -> VoiceSettings:
    """``web.voice`` from the deployment's config.

    Mistakes warn and are worked around (see :func:`_voice_inputs`), and an
    unreadable config gives the defaults: a settings mistake never blocks the
    chat. A relative ``model_dir`` is read from the project root, as the build
    reads it when it protects that directory from agent code.
    """
    try:
        from osprey_connectors.workspace import load_osprey_config

        voice = load_osprey_config().get("web", {}).get("voice", {})
    except Exception:
        logger.warning("Could not read web.voice; using the defaults", exc_info=True)
        voice = {}
    if not isinstance(voice, dict):
        voice = {}
    model_dir = str(voice.get("model_dir") or "").strip()
    return VoiceSettings(
        inputs=_voice_inputs(voice.get("inputs")),
        key=str(voice.get("key") or DEFAULT_KEY).strip() or DEFAULT_KEY,
        model=_model(voice.get("model")),
        model_dir=resolve_config_relative_path(model_dir) if model_dir else _default_model_dir(),
        threads=int(_number(voice, "threads", DEFAULT_THREADS, 1)),
        idle_minutes=float(_number(voice, "idle_minutes", DEFAULT_IDLE_MINUTES, 0)),
    )


@dataclass(frozen=True)
class SpeechStatus:
    """Whether voice input can work here, and if not, why."""

    available: bool
    model: str
    reason: str = ""


def status(settings: VoiceSettings) -> SpeechStatus:
    """Whether Whisper, ffmpeg and the model file are on the server, without
    importing Whisper or loading the model."""
    model = settings.model
    if importlib.util.find_spec("whisper") is None:
        return SpeechStatus(False, model, "Whisper is not installed on the server.")
    if shutil.which("ffmpeg") is None:
        return SpeechStatus(False, model, "ffmpeg is not installed on the server.")
    if not settings.model_file().is_file():
        return SpeechStatus(
            False,
            model,
            f"The Whisper model {model} is not on the server ({settings.model_file()}).",
        )
    return SpeechStatus(True, model)


class SpeechUnavailable(RuntimeError):
    """Voice input cannot work here (Whisper, ffmpeg or the model missing)."""


class SpeechBusy(RuntimeError):
    """This process already holds :data:`MAX_PENDING` clips."""


# ---- the worker process ----------------------------------------------------
# These run in the worker, never in the web process: the worker imports
# Whisper (and PyTorch), the web process does not.

_worker_model: Any = None


def _worker_init(model_file: str, threads: int) -> None:
    """Load the model once, from its file, with PyTorch held to *threads*."""
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch = importlib.import_module("torch")
    torch.set_num_threads(threads)
    whisper = importlib.import_module("whisper")
    global _worker_model
    # By path, so Whisper never downloads: status() checked the file is there.
    _worker_model = whisper.load_model(model_file)


def _worker_transcribe(path: str) -> str:
    """Transcribe the audio file at *path* to text."""
    result = _worker_model.transcribe(
        path,
        language="en",
        fp16=_worker_model.device.type == "cuda",
        temperature=0.0,
        condition_on_previous_text=False,
    )
    return spoken_text(result)


def spoken_text(result: dict[str, Any]) -> str:
    """The text of a Whisper result, without segments it judged probably silent."""
    segments = result.get("segments")
    if not segments:
        return str(result.get("text", "")).strip()
    kept = [
        str(segment.get("text", "")).strip()
        for segment in segments
        if float(segment.get("no_speech_prob", 0.0)) < NO_SPEECH_DROP
    ]
    return " ".join(part for part in kept if part).strip()


class Transcriber:
    """One worker process that holds the model, started on the first clip and
    stopped after :attr:`VoiceSettings.idle_minutes` without one.

    Clips run one at a time in the worker (on a CPU, two at once would each be
    slower than the two in turn); up to :data:`MAX_PENDING` wait or run, and
    more are refused as busy. A worker that dies (out of memory, a broken model
    file) fails its clip and is replaced on the next one.
    """

    def __init__(self, settings: VoiceSettings) -> None:
        self.settings = settings
        self._pool: ProcessPoolExecutor | None = None
        self._pending = 0
        self._idle: asyncio.TimerHandle | None = None

    def serves(self, settings: VoiceSettings) -> bool:
        """Whether this worker's model and threads are the ones *settings* asks for."""
        mine = self.settings
        return (mine.model_file(), mine.threads) == (settings.model_file(), settings.threads)

    def _start_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            s = self.settings
            logger.info("Starting the speech worker (model %s, %d threads)", s.model, s.threads)
            self._pool = ProcessPoolExecutor(
                max_workers=1,
                # A fresh interpreter: a fork would copy the web process.
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init,
                initargs=(str(s.model_file()), s.threads),
            )
        return self._pool

    async def transcribe(self, audio: bytes, suffix: str = ".webm") -> str:
        """Transcribe a recorded clip. The audio exists only for this call."""
        current = status(self.settings)
        if not current.available:
            raise SpeechUnavailable(current.reason)
        if self._pending >= MAX_PENDING:
            raise SpeechBusy("Voice input is busy with other clips. Try again in a moment.")
        loop = asyncio.get_running_loop()
        self._pending += 1
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        fd, path = tempfile.mkstemp(prefix="osprey-speech-", suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(audio)
            pool = self._start_pool()
            try:
                return await loop.run_in_executor(pool, _worker_transcribe, path)
            except BrokenProcessPool:
                self.close()
                raise
        finally:
            Path(path).unlink(missing_ok=True)
            self._pending -= 1
            if self._pending == 0 and self._pool is not None:
                self._idle = loop.call_later(self.settings.idle_minutes * 60, self.close)

    def close(self) -> None:
        """Stop the worker (it exits after any clip it is on) and free its memory."""
        if self._idle is not None:
            self._idle.cancel()
            self._idle = None
        if self._pool is not None:
            logger.info("Stopping the speech worker")
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None


_transcriber: Transcriber | None = None


def get_transcriber(settings: VoiceSettings) -> Transcriber:
    """This process's transcriber; a new one when the model or threads changed."""
    global _transcriber
    if _transcriber is None or not _transcriber.serves(settings):
        if _transcriber is not None:
            _transcriber.close()
        _transcriber = Transcriber(settings)
    else:
        _transcriber.settings = settings
    return _transcriber


def shutdown() -> None:
    """Stop the worker, if one runs (the web terminal's shutdown)."""
    if _transcriber is not None:
        _transcriber.close()
