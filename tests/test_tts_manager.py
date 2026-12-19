"""Tests for src/tts_manager.py engine routing, fallback, and text preprocessing."""
from __future__ import annotations

import asyncio
import shutil
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

import tts_manager as tts_mod
from tts_manager import TTSManager


# ---------------------------------------------------------------------------
# Voice catalog & fallback behavior
# ---------------------------------------------------------------------------


def test_tts_manager_voice_selection_and_unknown_fallback():
    mgr = TTSManager(engine="Piper", voice="GLaDOS")
    assert mgr.engine == "piper"
    assert mgr.voice == "glados"
    assert mgr.piper_model_path.name == "glados.onnx"
    assert mgr.piper_config_path.name == "glados.onnx.json"

    fallback = TTSManager(engine="kittentts", voice="nonexistent_voice")
    assert fallback.voice == "libritts_r"
    assert fallback.piper_model_path.name == "en_US-libritts_r-medium.onnx"


def test_set_voice_updates_valid_and_preserves_on_invalid():
    mgr = TTSManager(engine="piper", voice="libritts_r")
    mgr.set_voice("lessac")
    assert mgr.voice == "lessac"
    assert mgr.piper_model_path.name == "en_US-lessac-medium.onnx"

    mgr.set_voice("unknown_voice")
    assert mgr.voice == "lessac"

    voices = mgr.get_available_voices()
    assert set(voices.keys()) == {"libritts_r", "lessac", "glados"}


# ---------------------------------------------------------------------------
# Engine initialization routing
# ---------------------------------------------------------------------------


def test_initialize_kittentts_success_and_missing_dependency(monkeypatch):
    fake_instance = MagicMock()
    fake_pkg = types.ModuleType("kittentts")
    fake_pkg.KittenTTS = MagicMock(return_value=fake_instance)
    monkeypatch.setitem(sys.modules, "kittentts", fake_pkg)

    mgr = TTSManager(engine="kittentts", voice="libritts_r")
    asyncio.run(mgr.initialize())
    assert mgr.tts_instance is fake_instance

    info = mgr.get_engine_info()
    assert info["engine"] == "kittentts"
    assert info["voice_internal"] == "expr-voice-4-f"
    assert info["speed"] == 1.5

    # Missing kittentts raises ImportError
    monkeypatch.setitem(sys.modules, "kittentts", None)
    mgr2 = TTSManager(engine="kittentts")
    with pytest.raises(ImportError):
        asyncio.run(mgr2.initialize())


def test_initialize_piper_validates_files_and_binary(monkeypatch, tmp_path: Path):
    model = tmp_path / "glados.onnx"
    cfg = tmp_path / "glados.onnx.json"

    mgr = TTSManager(engine="piper", voice="glados")
    mgr.piper_model_path = model
    mgr.piper_config_path = cfg

    # Missing model raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Voice model"):
        asyncio.run(mgr.initialize())

    model.write_bytes(b"onnx")
    # Missing config raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Voice config"):
        asyncio.run(mgr.initialize())

    cfg.write_text("{}", encoding="utf-8")
    # Missing piper binary raises RuntimeError
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="Piper TTS not found"):
        asyncio.run(mgr.initialize())

    # Found in PATH succeeds
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/piper")
    asyncio.run(mgr.initialize())
    assert mgr.piper_cmd == "/usr/bin/piper"
    info = mgr.get_engine_info()
    assert info["engine"] == "piper"
    assert info["command"] == "/usr/bin/piper"
    assert info["model"] == "glados.onnx"


def test_initialize_piper_falls_back_to_sys_executable_dir(monkeypatch, tmp_path: Path):
    model = tmp_path / "glados.onnx"
    cfg = tmp_path / "glados.onnx.json"
    model.write_bytes(b"onnx")
    cfg.write_text("{}", encoding="utf-8")

    fake_bin = tmp_path / "custom_venv" / "bin"
    fake_bin.mkdir(parents=True)
    fake_python = fake_bin / "python"
    fake_piper = fake_bin / "piper"
    fake_python.write_text("", encoding="utf-8")
    fake_piper.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_piper.chmod(0o755)

    monkeypatch.setattr(sys, "executable", str(fake_python))
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    mgr = TTSManager(engine="piper", voice="glados")
    mgr.piper_model_path = model
    mgr.piper_config_path = cfg
    asyncio.run(mgr.initialize())
    assert mgr.piper_cmd == str(fake_piper)


def test_initialize_unsupported_engine_raises_value_error():
    mgr = TTSManager(engine="espeak")
    with pytest.raises(ValueError, match="Unsupported TTS engine"):
        asyncio.run(mgr.initialize())


# ---------------------------------------------------------------------------
# Text preprocessing for TTS
# ---------------------------------------------------------------------------


def test_prepare_text_strips_markdown_bullets_and_emojis():
    mgr = TTSManager(engine="piper", voice="libritts_r")
    raw = "**Hello** _world_! 🚀\n- First item\n2. Second `code` item 🔥"
    cleaned = mgr.prepare_text_for_tts(raw)

    assert "**" not in cleaned
    assert "_" not in cleaned
    assert "`" not in cleaned
    assert "🚀" not in cleaned
    assert "🔥" not in cleaned
    assert "Hello world!" in cleaned
    assert "First item" in cleaned
    assert "Second code item" in cleaned


def test_prepare_text_expands_abbreviations_and_punctuation():
    mgr = TTSManager(engine="piper", voice="glados")
    raw = "Dr. Smith drove 60MPH on Main St. at 72°F vs 20°C — 10lbs, 6ft, etc."
    cleaned = mgr.prepare_text_for_tts(raw)

    assert "Doctor Smith" in cleaned
    assert "60 miles per hour" in cleaned
    assert "Main Street" in cleaned
    assert "72 degrees Fahrenheit" in cleaned
    assert "versus" in cleaned
    assert "20 degrees Celsius" in cleaned
    assert "10 pounds" in cleaned
    assert "6 feet" in cleaned
    assert "et cetera" in cleaned
    assert "—" not in cleaned
    assert cleaned.endswith(".")


def test_prepare_text_preserves_terminal_punctuation_and_adds_period_when_missing():
    mgr = TTSManager()
    assert mgr.prepare_text_for_tts("Hello there") == "Hello there."
    assert mgr.prepare_text_for_tts("Are you ready?") == "Are you ready?"
    assert mgr.prepare_text_for_tts("Great job!") == "Great job!"


def test_prepare_text_preserves_snake_case_while_stripping_markdown_italics():
    mgr = TTSManager(engine="piper", voice="libritts_r")
    raw = "Check my_snake_case_var and foo_bar_baz with **bold**, __strong__, and _italic_!"
    cleaned = mgr.prepare_text_for_tts(raw)

    assert "my_snake_case_var" in cleaned
    assert "foo_bar_baz" in cleaned
    assert "with bold, strong, and italic!" in cleaned
    assert "mysnakecase" not in cleaned
    assert "foobar_baz" not in cleaned


def test_prepare_text_converts_double_newlines_to_periods_without_double_dots():
    mgr = TTSManager(engine="piper", voice="libritts_r")
    raw = "First paragraph\n\nSecond paragraph.\n\nThird line\nFourth line"
    cleaned = mgr.prepare_text_for_tts(raw)
    assert cleaned == "First paragraph. Second paragraph. Third line Fourth line."


# ---------------------------------------------------------------------------
# Speech synthesis routing (mocked KittenTTS & Piper subprocess)
# ---------------------------------------------------------------------------


def test_generate_speech_routes_to_kittentts():
    mgr = TTSManager(engine="kittentts")
    mgr.tts_instance = MagicMock()
    mgr.tts_instance.generate.return_value = [0.1, -0.2, 0.3]

    audio, sample_rate = asyncio.run(mgr.generate_speech("**Hello** world"))
    assert audio.dtype == np.float32
    assert np.allclose(audio, np.array([0.1, -0.2, 0.3], dtype=np.float32))
    assert sample_rate == 24000
    assert mgr.last_sample_rate == 24000
    mgr.tts_instance.generate.assert_called_once_with(
        "Hello world.", voice="expr-voice-4-f", speed=1.5
    )


def test_generate_speech_routes_to_piper_and_downmixes_stereo(monkeypatch, tmp_path: Path):
    mgr = TTSManager(engine="piper", voice="glados")
    mgr.piper_cmd = "/usr/bin/piper"
    mgr.piper_model_path = tmp_path / "glados.onnx"

    # Provide a closed tmp_path file handle wrapper so os.unlink works identically on Windows & Linux
    fake_wav = tmp_path / "out.wav"
    fake_wav.write_bytes(b"RIFF")

    class ClosedTempFile:
        def __init__(self, path: Path):
            self.name = str(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(
        tts_mod.tempfile, "NamedTemporaryFile", lambda **kwargs: ClosedTempFile(fake_wav)
    )

    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate = AsyncMock(return_value=(b"", b""))
    exec_mock = AsyncMock(return_value=fake_proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_mock)

    stereo = np.array([[0.2, 0.6], [-0.4, -0.2]], dtype=np.float64)
    sf_mod = sys.modules["soundfile"]
    monkeypatch.setattr(sf_mod, "read", MagicMock(return_value=(stereo, 16000)))

    audio, sample_rate = asyncio.run(mgr.generate_speech("Dr. Freeman"))
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert np.allclose(audio, np.array([0.4, -0.3], dtype=np.float32))
    assert sample_rate == 16000
    assert mgr.last_sample_rate == 16000
    assert not fake_wav.exists()  # temp wav cleaned up

    # Verify piper received cleaned UTF-8 text on stdin and expected flags
    called_cmd = exec_mock.call_args.args
    assert called_cmd[0] == "/usr/bin/piper"
    assert "--model" in called_cmd
    assert "--output_file" in called_cmd
    fake_proc.communicate.assert_awaited_once_with(b"Doctor Freeman.")


def test_generate_speech_piper_nonzero_exit_raises(monkeypatch, tmp_path: Path):
    mgr = TTSManager(engine="piper", voice="glados")
    mgr.piper_cmd = "/usr/bin/piper"

    fake_wav = tmp_path / "fail.wav"
    fake_wav.write_bytes(b"")

    class ClosedTempFile:
        name = str(fake_wav)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(
        tts_mod.tempfile, "NamedTemporaryFile", lambda **kwargs: ClosedTempFile()
    )

    fake_proc = MagicMock()
    fake_proc.returncode = 1
    fake_proc.communicate = AsyncMock(return_value=(b"", b"model load error"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=fake_proc))

    with pytest.raises(RuntimeError, match="Piper TTS failed: model load error"):
        asyncio.run(mgr.generate_speech("Hello"))


def test_generate_speech_unsupported_engine_raises():
    mgr = TTSManager(engine="unknown")
    with pytest.raises(ValueError, match="Unsupported TTS engine"):
        asyncio.run(mgr.generate_speech("Hello"))
