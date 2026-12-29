"""Tests for the Simple-view chat's speech-to-text (speech.py, routes/speech.py).

The worker process is real; the ``whisper``, ``torch`` and ``ffmpeg`` it finds
are small stand-ins put on its path, so these run without any of the three.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osprey.interfaces.web_terminal import speech
from osprey.interfaces.web_terminal.routes import speech as speech_routes
from tests._processes import kill_quietly, pid_gone, wait_gone

#: Answers with what the worker saw, then with a segment that is only noise.
#: The clip ``bad audio`` fails, and so does a model file that says ``broken``.
_WHISPER = """
import json, os, types
import torch

class Model:
    device = types.SimpleNamespace(type="cpu")

    def transcribe(self, path, **options):
        with open(path, "rb") as clip:
            if clip.read() == b"bad audio":
                raise RuntimeError(f"secret detail: {path}")
        seen = {"clip": path, "threads": torch.threads, "pid": os.getpid()}
        return {
            "segments": [
                {"text": f" {json.dumps(seen)}", "no_speech_prob": 0.05},
                {"text": " Thank you.", "no_speech_prob": 0.92},
            ]
        }

def load_model(path):
    with open(path) as weights:
        if weights.read() == "broken":
            raise RuntimeError("bad checkpoint")
    return Model()
"""


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A server with Whisper, ffmpeg and the default model; its model directory."""
    (tmp_path / "torch.py").write_text("def set_num_threads(n):\n    global threads; threads = n\n")
    (tmp_path / "whisper.py").write_text(_WHISPER)
    (tmp_path / "ffmpeg").touch(mode=0o755)
    (tmp_path / "small.en.pt").write_text("weights")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    return tmp_path


@pytest.fixture
def client(server):
    app = FastAPI()
    app.include_router(speech_routes.router)
    app.state.transcriber = speech.Transcriber(speech.VoiceSettings(model_dir=server))
    with TestClient(app) as opened:
        yield opened
    app.state.transcriber.close()


# ---- the routes ------------------------------------------------------------


def _no_whisper(monkeypatch, _server):
    monkeypatch.setitem(sys.modules, "whisper", None)


def _no_ffmpeg(monkeypatch, _server):
    monkeypatch.setenv("PATH", "")


def _no_model(_monkeypatch, server):
    (server / "small.en.pt").unlink()


def test_status_offers_voice_when_the_server_has_all_it_needs(client):
    assert client.get("/api/speech/status").json() == {
        "available": True,
        "model": "small.en",
        "reason": "",
        "inputs": ["button"],
        "shortcut": "Ctrl+Shift+Space",
    }


@pytest.mark.parametrize(
    ("take_away", "reason"),
    [(_no_whisper, "Whisper is not"), (_no_ffmpeg, "ffmpeg is not"), (_no_model, "small.en.pt")],
)
def test_without_one_of_the_three_voice_is_off_and_says_why(
    client, server, monkeypatch, take_away, reason
):
    take_away(monkeypatch, server)
    status = client.get("/api/speech/status").json()
    assert status["available"] is False
    assert reason in status["reason"]
    refused = client.post("/api/speech/transcribe", content=b"audio")
    assert (refused.status_code, refused.json()) == (503, {"error": status["reason"]})


def test_a_clip_comes_back_as_text_and_is_kept_nowhere(client, tmp_path, monkeypatch):
    clips = tmp_path / "clips"
    clips.mkdir()
    monkeypatch.setattr(speech.tempfile, "tempdir", str(clips))
    heard = client.post(
        "/api/speech/transcribe",
        content=b"audio",
        headers={"Content-Type": "audio/ogg;codecs=opus"},
    )
    assert heard.status_code == 200
    seen = json.loads(heard.json()["text"])  # the probably-silent "Thank you." is dropped
    assert Path(seen["clip"]).parent == clips
    assert seen["clip"].endswith(".ogg")  # what ffmpeg reads the format by
    assert list(clips.iterdir()) == []

    failed = client.post("/api/speech/transcribe", content=b"bad audio")
    assert failed.status_code == 500
    assert "secret" not in failed.text
    assert list(clips.iterdir()) == []


def _over_the_limit():
    for _ in range(speech.MAX_CLIP_BYTES // 65536 + 2):
        yield b"x" * 65536


@pytest.mark.parametrize(
    ("content", "headers", "status"),
    [
        (b"", {}, 400),
        # Refused by the length it states, before the body is read.
        (b"x", {"Content-Length": str(speech.MAX_CLIP_BYTES + 1)}, 413),
        # Sent without a length: cut off at the limit.
        (_over_the_limit(), {}, 413),
    ],
    ids=["empty", "stated-too-long", "chunked-too-long"],
)
def test_a_clip_of_no_use_never_reaches_the_worker(client, content, headers, status):
    refused = client.post("/api/speech/transcribe", content=content, headers=headers)
    assert refused.status_code == status


# ---- the worker process ----------------------------------------------------


async def test_the_worker_keeps_the_model_between_clips_and_ends_when_idle(server):
    transcriber = speech.Transcriber(
        speech.VoiceSettings(model_dir=server, threads=2, idle_minutes=0)
    )
    first, second = [json.loads(await transcriber.transcribe(clip)) for clip in (b"one", b"two")]
    assert first["pid"] == second["pid"] != os.getpid()
    assert first["threads"] == 2
    assert "whisper" not in sys.modules  # nor PyTorch: the web process never loads them
    await wait_gone([first["pid"]])


async def test_a_worker_that_dies_fails_its_clip_and_is_replaced(server):
    transcriber = speech.Transcriber(speech.VoiceSettings(model_dir=server))
    (server / "small.en.pt").write_text("broken")
    with pytest.raises(BrokenProcessPool):
        await transcriber.transcribe(b"audio")
    (server / "small.en.pt").write_text("weights")
    assert await transcriber.transcribe(b"audio")
    transcriber.close()


async def test_more_clips_than_may_wait_are_refused_as_busy(server):
    transcriber = speech.Transcriber(speech.VoiceSettings(model_dir=server))
    waiting = [
        asyncio.create_task(transcriber.transcribe(b"audio")) for _ in range(speech.MAX_PENDING)
    ]
    await asyncio.sleep(0)
    with pytest.raises(speech.SpeechBusy):
        await transcriber.transcribe(b"one more")
    await asyncio.gather(*waiting)
    transcriber.close()


def test_the_worker_ends_with_a_web_process_that_is_killed(server):
    web = textwrap.dedent(
        f"""
        import asyncio, os, pathlib, signal
        from osprey.interfaces.web_terminal import speech

        settings = speech.VoiceSettings(model_dir=pathlib.Path({str(server)!r}))
        print(asyncio.run(speech.Transcriber(settings).transcribe(b"audio")), flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
        """
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    with subprocess.Popen(
        [sys.executable, "-c", web], env=env, stdout=subprocess.PIPE, text=True
    ) as process:
        worker = json.loads(process.stdout.readline())["pid"]
    try:
        assert pid_gone(worker)
    finally:
        kill_quietly([worker])


# ---- web.voice -------------------------------------------------------------


@pytest.mark.parametrize(
    ("voice", "read", "warning"),
    [
        (None, {}, None),
        (
            {
                "inputs": ["key"],
                "shortcut": "F8",
                "model": "base.en",
                "model_dir": "/opt/whisper",
                "threads": 8,
                "idle_minutes": 0,
            },
            {
                "inputs": ("key",),
                "shortcut": "F8",
                "model": "base.en",
                "model_dir": Path("/opt/whisper"),
                "threads": 8,
                "idle_minutes": 0,
            },
            None,
        ),
        ({"inputs": [" Key ", "BUTTON"]}, {"inputs": ("button", "key")}, None),
        ({"inputs": []}, {"inputs": ()}, None),
        # Both use the icon.
        ({"inputs": ["button", "mic", "key"]}, {"inputs": ("key", "mic")}, "button and mic"),
        ({"inputs": ["key", "mike"]}, {"inputs": ("key",)}, "mike"),
        ({"inputs": ["mike"]}, {}, "mike"),
        ({"inputs": "key"}, {}, "web.voice.inputs must be a list"),
        ("mic", {}, None),
        # A path would sit outside the protected model_dir.
        ({"model": "/srv/models/site.pt"}, {}, "web.voice.model_dir"),
        ({"threads": 0}, {}, "web.voice.threads"),
        ({"threads": True}, {}, "web.voice.threads"),
        ({"idle_minutes": -1}, {}, "web.voice.idle_minutes"),
    ],
)
def test_web_voice_is_read_and_a_mistake_in_it_gives_the_default(
    monkeypatch, caplog, voice, read, warning
):
    monkeypatch.setenv("XDG_CACHE_HOME", "/srv/cache")
    monkeypatch.setattr(
        "osprey_connectors.workspace.load_osprey_config", lambda: {"web": {"voice": voice}}
    )
    defaults = {
        "inputs": ("button",),
        "shortcut": "Ctrl+Shift+Space",
        "model": "small.en",
        "model_dir": Path("/srv/cache/whisper"),
        "threads": 4,
        "idle_minutes": 10,
    }
    assert speech.voice_settings() == speech.VoiceSettings(**{**defaults, **read})
    assert (warning or "") in caplog.text
    assert bool(caplog.records) == bool(warning)
