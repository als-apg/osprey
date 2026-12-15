"""Tests for the Simple-view chat's speech-to-text (speech.py, routes/speech.py).

Whisper itself is never loaded here. Most tests run the worker's function on a
thread with a stand-in model; the worker-process tests start a real worker
whose ``whisper`` and ``torch`` are small stand-in modules put on its path, so
these run without Whisper, PyTorch or ffmpeg installed. What is pinned:
availability is reported honestly (the model file included); probably-silent
segments are dropped; the clip exists only during transcription, whatever
happens; the worker holds the model, caps its threads, stops when idle and is
replaced when it dies; the routes answer with the transcript or a clear error
and never store audio.
"""

from __future__ import annotations

import asyncio
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal import speech
from osprey.interfaces.web_terminal.routes import speech as speech_routes


class FakeDevice:
    type = "cpu"


class FakeModel:
    """Stands in for a Whisper model; records the files it was given."""

    device = FakeDevice()

    def __init__(self, result=None, error: Exception | None = None):
        self.result = result or {"text": " read the beam current", "segments": []}
        self.error = error
        self.paths: list[str] = []
        self.existed: list[bool] = []
        self.options: dict = {}

    def transcribe(self, path, **options):
        self.paths.append(path)
        self.existed.append(Path(path).exists())
        self.options = options
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def model_dir(tmp_path):
    """A model directory holding small.en, as a fetched model leaves it."""
    directory = tmp_path / "whisper"
    directory.mkdir()
    (directory / "small.en.pt").write_bytes(b"weights")
    return directory


@pytest.fixture
def installed(monkeypatch):
    """Pretend Whisper and ffmpeg are installed."""
    monkeypatch.setattr(speech.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(speech.shutil, "which", lambda name: "/usr/bin/ffmpeg")


@pytest.fixture(autouse=True)
def no_worker_left():
    yield
    speech.shutdown()
    speech._transcriber = None


def threaded(monkeypatch, settings: speech.VoiceSettings, model: FakeModel) -> speech.Transcriber:
    """A transcriber whose worker is a thread running the worker's function on *model*."""
    monkeypatch.setattr(speech, "_worker_model", model)
    transcriber = speech.Transcriber(settings)
    monkeypatch.setattr(
        transcriber, "_start_pool", lambda: transcriber._pool or _thread_pool(transcriber)
    )
    return transcriber


def _thread_pool(transcriber: speech.Transcriber) -> ThreadPoolExecutor:
    transcriber._pool = ThreadPoolExecutor(max_workers=1)  # type: ignore[assignment]
    return transcriber._pool  # type: ignore[return-value]


# ---- availability ----------------------------------------------------------


def test_status_reports_missing_whisper(monkeypatch, model_dir):
    monkeypatch.setattr(speech.importlib.util, "find_spec", lambda name: None)
    current = speech.status(speech.VoiceSettings(model_dir=model_dir))
    assert current.available is False
    assert "Whisper" in current.reason


def test_status_reports_missing_ffmpeg(monkeypatch, model_dir):
    monkeypatch.setattr(speech.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(speech.shutil, "which", lambda name: None)
    current = speech.status(speech.VoiceSettings(model_dir=model_dir))
    assert current.available is False
    assert "ffmpeg" in current.reason


@pytest.mark.usefixtures("installed")
def test_status_reports_a_model_that_was_never_fetched(tmp_path):
    current = speech.status(speech.VoiceSettings(model_dir=tmp_path))
    assert current.available is False
    assert "small.en" in current.reason
    assert str(tmp_path / "small.en.pt") in current.reason


@pytest.mark.usefixtures("installed")
def test_status_available_when_all_three_are_there(model_dir):
    assert speech.status(speech.VoiceSettings(model_dir=model_dir)).available is True


@pytest.mark.parametrize(
    ("model", "file"),
    [("base.en", "base.en.pt"), ("turbo", "large-v3-turbo.pt"), ("large", "large-v3.pt")],
)
def test_a_model_name_finds_the_file_whisper_keeps_for_it(tmp_path, model, file):
    assert speech.VoiceSettings(model=model, model_dir=tmp_path).model_file() == tmp_path / file


def test_a_site_model_is_found_by_its_name(tmp_path):
    settings = speech.VoiceSettings(model="site-tuned", model_dir=tmp_path)
    assert settings.model_file() == tmp_path / "site-tuned.pt"


# ---- spoken_text -----------------------------------------------------------


def test_spoken_text_drops_probably_silent_segments():
    result = {
        "text": "read the beam current Thank you.",
        "segments": [
            {"text": " read the beam current", "no_speech_prob": 0.05},
            {"text": " Thank you.", "no_speech_prob": 0.92},
        ],
    }
    assert speech.spoken_text(result) == "read the beam current"


def test_spoken_text_without_segments_uses_the_text():
    assert speech.spoken_text({"text": "  hello  "}) == "hello"


def test_spoken_text_of_silence_is_empty():
    result = {"text": " you", "segments": [{"text": " you", "no_speech_prob": 0.95}]}
    assert speech.spoken_text(result) == ""


# ---- transcription ---------------------------------------------------------


@pytest.mark.usefixtures("installed")
def test_transcribe_uses_the_conservative_settings(monkeypatch, model_dir):
    model = FakeModel()
    t = threaded(monkeypatch, speech.VoiceSettings(model_dir=model_dir), model)
    assert asyncio.run(t.transcribe(b"audio", ".webm")) == "read the beam current"
    assert model.options == {
        "language": "en",
        "fp16": False,
        "temperature": 0.0,
        "condition_on_previous_text": False,
    }


@pytest.mark.usefixtures("installed")
def test_the_clip_exists_only_during_transcription(monkeypatch, model_dir):
    model = FakeModel()
    t = threaded(monkeypatch, speech.VoiceSettings(model_dir=model_dir), model)
    asyncio.run(t.transcribe(b"audio", ".webm"))
    assert model.existed == [True]
    assert model.paths[0].endswith(".webm")
    assert not Path(model.paths[0]).exists()


@pytest.mark.usefixtures("installed")
def test_the_clip_is_deleted_even_when_transcription_fails(monkeypatch, model_dir):
    model = FakeModel(error=RuntimeError("ffmpeg failed"))
    t = threaded(monkeypatch, speech.VoiceSettings(model_dir=model_dir), model)
    with pytest.raises(RuntimeError):
        asyncio.run(t.transcribe(b"audio", ".webm"))
    assert not Path(model.paths[0]).exists()


def test_transcribe_refuses_when_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(speech.importlib.util, "find_spec", lambda name: None)
    t = threaded(monkeypatch, speech.VoiceSettings(model_dir=tmp_path), FakeModel())
    with pytest.raises(speech.SpeechUnavailable):
        asyncio.run(t.transcribe(b"audio"))


@pytest.mark.usefixtures("installed")
def test_clips_past_the_limit_are_refused_as_busy(monkeypatch, model_dir):
    t = threaded(monkeypatch, speech.VoiceSettings(model_dir=model_dir), FakeModel())
    t._pending = speech.MAX_PENDING
    with pytest.raises(speech.SpeechBusy):
        asyncio.run(t.transcribe(b"audio"))


@pytest.mark.usefixtures("installed")
def test_the_worker_stops_after_the_idle_time(monkeypatch, model_dir):
    t = threaded(
        monkeypatch, speech.VoiceSettings(model_dir=model_dir, idle_minutes=0), FakeModel()
    )

    async def talk_then_wait():
        await t.transcribe(b"audio")
        assert t._pool is not None
        await asyncio.sleep(0.01)

    asyncio.run(talk_then_wait())
    assert t._pool is None


@pytest.mark.usefixtures("installed")
def test_a_clip_inside_the_idle_time_keeps_the_worker(monkeypatch, model_dir):
    t = threaded(monkeypatch, speech.VoiceSettings(model_dir=model_dir), FakeModel())

    async def talk_twice():
        await t.transcribe(b"one")
        first = t._pool
        await t.transcribe(b"two")
        return first

    assert asyncio.run(talk_twice()) is t._pool


def test_a_new_model_gets_a_new_transcriber(model_dir):
    first = speech.get_transcriber(speech.VoiceSettings(model_dir=model_dir))
    assert (
        speech.get_transcriber(speech.VoiceSettings(model_dir=model_dir, idle_minutes=1)) is first
    )
    assert (
        speech.get_transcriber(speech.VoiceSettings(model="base.en", model_dir=model_dir))
        is not first
    )
    assert speech.get_transcriber(speech.VoiceSettings(model_dir=model_dir, threads=2)) is not first


# ---- the worker process ----------------------------------------------------


@pytest.fixture
def stand_in_whisper(tmp_path, monkeypatch):
    """``whisper`` and ``torch`` stand-ins on the path a spawned worker inherits.

    The model answers with the name it was loaded as, the threads PyTorch was
    held to and the worker's pid. A model named ``broken`` fails to load.
    """
    lib = tmp_path / "stand-ins"
    lib.mkdir()
    (lib / "torch.py").write_text(
        textwrap.dedent(
            """
            threads = None
            def set_num_threads(n):
                global threads
                threads = n
            """
        )
    )
    (lib / "whisper.py").write_text(
        textwrap.dedent(
            """
            import os
            import torch

            class _Device:
                type = "cpu"

            class _Model:
                device = _Device()
                def __init__(self, name):
                    self.name = name
                def transcribe(self, path, **options):
                    text = f"{self.name} {torch.threads} {os.getpid()}"
                    return {"text": text, "segments": []}

            def load_model(path):
                name = os.path.basename(path).removesuffix(".pt")
                if name == "broken":
                    raise RuntimeError("bad checkpoint")
                return _Model(name)
            """
        )
    )
    monkeypatch.syspath_prepend(str(lib))
    sys.modules.pop("whisper", None)
    return lib


@pytest.mark.usefixtures("installed", "stand_in_whisper")
def test_the_worker_holds_the_model_with_its_threads_capped(model_dir):
    t = speech.Transcriber(speech.VoiceSettings(model_dir=model_dir, threads=2))

    async def talk_twice():
        return [await t.transcribe(b"one"), await t.transcribe(b"two")]

    first, second = asyncio.run(talk_twice())
    name, threads, pid = first.split()
    assert (name, threads) == ("small.en", "2")
    assert int(pid) != __import__("os").getpid()
    assert second == first  # the same worker, the model loaded once
    assert "whisper" not in sys.modules  # never imported by the web process
    t.close()


@pytest.mark.usefixtures("installed", "stand_in_whisper")
def test_a_worker_that_cannot_load_fails_its_clip_and_is_replaced(tmp_path):
    (tmp_path / "broken.pt").write_bytes(b"weights")
    broken = speech.VoiceSettings(model="broken", model_dir=tmp_path)
    t = speech.Transcriber(broken)
    with pytest.raises(BrokenProcessPool):
        asyncio.run(t.transcribe(b"audio"))
    assert t._pool is None

    (tmp_path / "small.en.pt").write_bytes(b"weights")
    t.settings = speech.VoiceSettings(model_dir=tmp_path)
    assert asyncio.run(t.transcribe(b"audio")).startswith("small.en ")
    t.close()


# ---- web.voice -------------------------------------------------------------


def config_says(monkeypatch, config):
    """The deployment's config is *config* (or raises it, if an exception)."""

    def load():
        if isinstance(config, Exception):
            raise config
        return config

    monkeypatch.setattr("osprey_connectors.workspace.load_osprey_config", load)


def test_voice_defaults(monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", "/srv/cache")
    config_says(monkeypatch, {})
    assert speech.voice_settings() == speech.VoiceSettings(
        inputs=("button",),
        key="Ctrl+Shift+Space",
        model="small.en",
        model_dir=Path("/srv/cache/whisper"),
        threads=4,
        idle_minutes=10.0,
    )


@pytest.mark.parametrize(
    ("listed", "inputs"),
    [
        (["button"], ("button",)),
        (["key"], ("key",)),
        (["mic"], ("mic",)),
        (["button", "key"], ("button", "key")),
        (["key", "mic"], ("key", "mic")),
        ([" Key ", "BUTTON"], ("button", "key")),
        (["key", "key"], ("key",)),
        ([], ()),
    ],
)
def test_voice_inputs_are_read_from_web_voice(monkeypatch, listed, inputs):
    config_says(monkeypatch, {"web": {"voice": {"inputs": listed}}})
    assert speech.voice_settings().inputs == inputs


def test_button_gives_way_to_mic_and_says_so(monkeypatch, caplog):
    config_says(monkeypatch, {"web": {"voice": {"inputs": ["button", "mic", "key"]}}})
    assert speech.voice_settings().inputs == ("key", "mic")
    assert "button and mic" in caplog.text


def test_unknown_inputs_are_ignored_with_a_warning(monkeypatch, caplog):
    config_says(monkeypatch, {"web": {"voice": {"inputs": ["button", "mike"]}}})
    assert speech.voice_settings().inputs == ("button",)
    assert "mike" in caplog.text


@pytest.mark.parametrize("listed", [["mike"], "button", 3])
def test_a_list_with_nothing_usable_or_not_a_list_is_the_default(monkeypatch, listed):
    config_says(monkeypatch, {"web": {"voice": {"inputs": listed}}})
    assert speech.voice_settings().inputs == ("button",)


def test_the_rest_of_web_voice_is_read(monkeypatch):
    config_says(
        monkeypatch,
        {
            "web": {
                "voice": {
                    "inputs": ["key"],
                    "key": "F8",
                    "model": "base.en",
                    "model_dir": "/opt/whisper",
                    "threads": 8,
                    "idle_minutes": 0,
                }
            }
        },
    )
    assert speech.voice_settings() == speech.VoiceSettings(
        ("key",), "F8", "base.en", Path("/opt/whisper"), 8, 0.0
    )


@pytest.mark.parametrize("model", ["/srv/models/site.pt", "site.pt", "models/site"])
def test_a_model_path_warns_and_gives_the_default(monkeypatch, caplog, model):
    config_says(monkeypatch, {"web": {"voice": {"model": model}}})
    assert speech.voice_settings().model == "small.en"
    assert "web.voice.model_dir" in caplog.text


@pytest.mark.parametrize(
    ("key", "value"),
    [("threads", 0), ("threads", "four"), ("threads", True), ("idle_minutes", -1)],
)
def test_a_bad_number_warns_and_gives_the_default(monkeypatch, caplog, key, value):
    config_says(monkeypatch, {"web": {"voice": {key: value}}})
    settings = speech.voice_settings()
    assert (settings.threads, settings.idle_minutes) == (4, 10.0)
    assert f"web.voice.{key}" in caplog.text


@pytest.mark.parametrize(
    "config", [RuntimeError("no config.yml"), {"web": {"voice": "mic"}}, {"web": {"voice": None}}]
)
def test_an_unreadable_or_malformed_web_voice_gives_the_defaults(monkeypatch, config):
    config_says(monkeypatch, config)
    assert speech.voice_settings() == speech.VoiceSettings()


# ---- routes ----------------------------------------------------------------


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(speech_routes.router)
    return TestClient(app)


@pytest.fixture
def settings(monkeypatch, model_dir):
    """The deployment's web.voice: the defaults, with the model in *model_dir*."""
    value = speech.VoiceSettings(model_dir=model_dir)
    monkeypatch.setattr(speech, "voice_settings", lambda: value)
    return value


def test_status_route(client, monkeypatch, tmp_path):
    monkeypatch.setattr(speech.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(speech.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        speech,
        "voice_settings",
        lambda: speech.VoiceSettings(("key", "mic"), "F8", "base.en", tmp_path),
    )
    assert client.get("/api/speech/status").json() == {
        "available": False,
        "model": "base.en",
        "reason": "ffmpeg is not installed on the server.",
        "inputs": ["key", "mic"],
        "key": "F8",
    }


@pytest.mark.usefixtures("installed", "settings")
def test_transcribe_route_returns_the_text(client, monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(speech, "get_transcriber", lambda s: threaded(monkeypatch, s, model))
    res = client.post(
        "/api/speech/transcribe",
        content=b"audio",
        headers={"Content-Type": "audio/ogg;codecs=opus"},
    )
    assert res.status_code == 200
    assert res.json() == {"text": "read the beam current"}
    assert model.paths[0].endswith(".ogg")


@pytest.mark.usefixtures("installed", "settings")
def test_transcribe_route_rejects_an_empty_clip(client):
    res = client.post("/api/speech/transcribe", content=b"", headers={"Content-Type": "audio/webm"})
    assert res.status_code == 400


@pytest.mark.usefixtures("installed", "settings")
def test_transcribe_route_rejects_an_oversized_clip(client):
    too_big = b"x" * (speech.MAX_CLIP_BYTES + 1)
    res = client.post(
        "/api/speech/transcribe", content=too_big, headers={"Content-Type": "audio/webm"}
    )
    assert res.status_code == 413


@pytest.mark.usefixtures("installed", "settings")
def test_a_clip_sent_without_a_length_is_cut_off_at_the_limit(client):
    def chunks():
        for _ in range(speech.MAX_CLIP_BYTES // 65536 + 2):
            yield b"x" * 65536

    res = client.post(
        "/api/speech/transcribe", content=chunks(), headers={"Content-Type": "audio/webm"}
    )
    assert res.status_code == 413


@pytest.mark.usefixtures("settings")
def test_transcribe_route_says_when_unavailable(client, monkeypatch):
    monkeypatch.setattr(speech.importlib.util, "find_spec", lambda name: None)
    res = client.post(
        "/api/speech/transcribe", content=b"a", headers={"Content-Type": "audio/webm"}
    )
    assert res.status_code == 503
    assert res.json() == {"error": "Whisper is not installed on the server."}


@pytest.mark.usefixtures("installed")
def test_transcribe_route_says_when_busy(client, monkeypatch, settings):
    busy = threaded(monkeypatch, settings, FakeModel())
    busy._pending = speech.MAX_PENDING
    monkeypatch.setattr(speech, "get_transcriber", lambda s: busy)
    res = client.post(
        "/api/speech/transcribe", content=b"a", headers={"Content-Type": "audio/webm"}
    )
    assert res.status_code == 503
    assert "busy" in res.json()["error"]


@pytest.mark.usefixtures("installed", "settings")
def test_transcribe_route_hides_internal_errors(client, monkeypatch):
    model = FakeModel(error=RuntimeError("secret internal detail"))
    monkeypatch.setattr(speech, "get_transcriber", lambda s: threaded(monkeypatch, s, model))
    res = client.post(
        "/api/speech/transcribe", content=b"a", headers={"Content-Type": "audio/webm"}
    )
    assert res.status_code == 500
    assert "secret" not in res.text
