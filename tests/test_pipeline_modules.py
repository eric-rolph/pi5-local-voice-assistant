"""Targeted unit tests for extracted pipeline modules in src/."""
from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

import audio_pipeline
import audio_playback
import config_loader
import llm_pipeline
import voice_ai_assistant as va_mod
import voice_commands


# ---------------------------------------------------------------------------
# config_loader
# ---------------------------------------------------------------------------


def test_get_default_config_returns_isolated_copy():
    cfg1 = config_loader.get_default_config()
    cfg2 = config_loader.get_default_config()
    cfg1["audio"]["sample_rate"] = 48000
    assert cfg2["audio"]["sample_rate"] == 16000


def test_load_config_handles_empty_and_non_dict_yaml(tmp_path: Path):
    empty_file = tmp_path / "empty.yaml"
    empty_file.write_text("", encoding="utf-8")
    assert config_loader.load_config(empty_file)["audio"]["sample_rate"] == 16000

    list_file = tmp_path / "list.yaml"
    list_file.write_text("- item1\n- item2\n", encoding="utf-8")
    assert config_loader.load_config(list_file)["hardware"]["voice_bonnet"]["button_pin"] == "D17"


def test_get_cpu_temperature_custom_path_and_invalid_content(tmp_path: Path):
    good = tmp_path / "temp_good"
    good.write_text("61250\n", encoding="utf-8")
    assert config_loader.get_cpu_temperature(str(good)) == pytest.approx(61.25)

    bad = tmp_path / "temp_bad"
    bad.write_text("not-a-number\n", encoding="utf-8")
    assert config_loader.get_cpu_temperature(str(bad)) == 0.0


def test_setup_logging_creates_log_directory(tmp_path: Path):
    log_dir = tmp_path / "nested_logs"
    logger = config_loader.setup_logging(
        {"logging": {"level": "DEBUG"}},
        logger_name="test.config_loader",
        log_dir=log_dir,
    )
    assert log_dir.is_dir()
    assert isinstance(logger, logging.Logger)
    assert logger.name == "test.config_loader"


def test_optimize_cpu_affinity_success_and_error(monkeypatch):
    captured = {}

    class FakeProcess:
        def cpu_affinity(self, cores):
            captured["cores"] = cores

    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=FakeProcess))
    assert config_loader.optimize_cpu_affinity(cores=(2, 3)) is True
    assert captured["cores"] == [2, 3]

    class FailingProcess:
        def cpu_affinity(self, cores):
            raise PermissionError("denied")

    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=FailingProcess))
    assert config_loader.optimize_cpu_affinity(cores=(2, 3)) is False


# ---------------------------------------------------------------------------
# audio_pipeline
# ---------------------------------------------------------------------------


def test_update_running_average():
    assert audio_pipeline.update_running_average(0.0, 0, 2.0) == pytest.approx(2.0)
    assert audio_pipeline.update_running_average(2.0, 1, 4.0) == pytest.approx(3.0)
    assert audio_pipeline.update_running_average(3.0, 2, 6.0) == pytest.approx(4.0)
    # Negative count defensively treated as 0
    assert audio_pipeline.update_running_average(9.0, -3, 1.5) == pytest.approx(1.5)


def test_compute_chunk_peak_and_silence_detection():
    assert audio_pipeline.compute_chunk_peak(b"") == 0.0
    assert audio_pipeline.is_silence_chunk(b"") is True

    quiet = np.array([100, -500, 999], dtype=np.int16).tobytes()
    loud = np.array([100, -1500, 200], dtype=np.int16).tobytes()
    assert audio_pipeline.compute_chunk_peak(quiet) == pytest.approx(999.0)
    assert audio_pipeline.is_silence_chunk(quiet, threshold=1000.0) is True
    assert audio_pipeline.compute_chunk_peak(loud) == pytest.approx(1500.0)
    assert audio_pipeline.is_silence_chunk(loud, threshold=1000.0) is False


def test_resolve_vad_settings_derives_chunk_limit_and_threshold_from_config():
    assert audio_pipeline.compute_silence_chunk_limit(22050, 1024, 2.0) == 43
    assert audio_pipeline.compute_silence_chunk_limit(16000, 1024, 1.5) == 23
    assert audio_pipeline.compute_silence_chunk_limit(0, 1024, 2.0) == audio_pipeline.DEFAULT_SILENCE_CHUNKS

    cfg = {
        "audio": {
            "sample_rate": 22050,
            "chunk_size": 1024,
            "silence_threshold": 650,
            "vad_enabled": False,
        },
        "pipeline": {
            "silence_duration": 2.0,
        },
    }
    vad_enabled, threshold, chunk_limit = audio_pipeline.resolve_vad_settings(cfg)
    assert vad_enabled is False
    assert threshold == pytest.approx(650.0)
    assert chunk_limit == 43


def test_record_audio_sync_stops_on_stop_event_and_silence(monkeypatch, tmp_path: Path):
    loud_chunk = np.full(16, 2000, dtype=np.int16).tobytes()
    silent_chunk = np.zeros(16, dtype=np.int16).tobytes()

    # 1. stop_event stops immediately after 2 frames (never touches any Debouncer/button)
    stream = MagicMock()
    stop_event = threading.Event()
    read_calls = {"count": 0}

    def read_loud(_chunk_size, exception_on_overflow=False):
        read_calls["count"] += 1
        if read_calls["count"] >= 2:
            stop_event.set()
        return loud_chunk

    stream.read.side_effect = read_loud
    fake_audio = MagicMock()
    fake_audio.open.return_value = stream

    written = {}

    def fake_write(path, data, sr):
        written["path"] = path
        written["len"] = len(data)
        written["sr"] = sr

    monkeypatch.setattr(audio_pipeline.sf, "write", fake_write)
    out_wav = tmp_path / "rec1.wav"

    class FakeTemp:
        name = str(out_wav)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(audio_pipeline.tempfile, "NamedTemporaryFile", lambda **kw: FakeTemp())

    path = audio_pipeline.record_audio_sync(
        audio=fake_audio,
        stop_event=stop_event,
        audio_config={
            "sample_rate": 16000,
            "channels": 1,
            "chunk_size": 16,
            "max_record_duration": 5,
        },
    )
    assert path == str(out_wav)
    assert written["len"] == 32  # 2 frames * 16 samples
    assert written["sr"] == 16000
    stream.stop_stream.assert_called_once()
    stream.close.assert_called_once()

    # 2. Sustained silence stops using config-derived silence_chunk_limit & threshold
    stream2 = MagicMock()
    quiet_below_custom = np.full(16, 400, dtype=np.int16).tobytes()
    stream2.read.return_value = quiet_below_custom
    fake_audio2 = MagicMock()
    fake_audio2.open.return_value = stream2

    # sample_rate=160, chunk_size=16, silence_duration=0.3 -> chunk_limit = 3
    audio_pipeline.record_audio_sync(
        audio=fake_audio2,
        stop_event=threading.Event(),
        audio_config={
            "sample_rate": 160,
            "channels": 1,
            "chunk_size": 16,
            "max_record_duration": 5,
            "silence_threshold": 500,
        },
        pipeline_config={"silence_duration": 0.3},
        min_chunks_before_silence=2,
    )
    # frames 1,2 warm-up; frames 3,4,5,6 hit silence_count = 1,2,3,4 (>3 -> break)
    assert stream2.read.call_count == 6
    stream2.stop_stream.assert_called_once()
    stream2.close.assert_called_once()

    # 3. vad_enabled=False ignores silence until stop_event fires
    stream3 = MagicMock()
    stop_event3 = threading.Event()
    calls3 = {"count": 0}

    def read_silent_until_stop(_chunk_size, exception_on_overflow=False):
        calls3["count"] += 1
        if calls3["count"] >= 8:
            stop_event3.set()
        return silent_chunk

    stream3.read.side_effect = read_silent_until_stop
    fake_audio3 = MagicMock()
    fake_audio3.open.return_value = stream3

    audio_pipeline.record_audio_sync(
        audio=fake_audio3,
        stop_event=stop_event3,
        audio_config={
            "sample_rate": 160,
            "channels": 1,
            "chunk_size": 16,
            "max_record_duration": 5,
            "silence_threshold": 500,
            "vad_enabled": False,
        },
        pipeline_config={"silence_duration": 0.1},
        min_chunks_before_silence=1,
    )
    assert stream3.read.call_count == 8


# ---------------------------------------------------------------------------
# llm_pipeline
# ---------------------------------------------------------------------------


def test_clean_llm_response_handles_all_artifacts_and_newlines():
    raw = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>"
        "<|start_header_id|>user<|end_header_id|>"
        "<|start_header_id|>assistant<|end_header_id|>"
        "Line one.\n\n\n\nLine two.<|eot_id|>\n\nQ: Follow-up"
    )
    assert llm_pipeline.clean_llm_response(raw) == "Line one.\nLine two."

    gemma_raw = (
        "<bos><start_of_turn>model\nHello from Gemma!<end_of_turn>"
        "\n<start_of_turn>user\nWhat next?"
    )
    assert llm_pipeline.clean_llm_response(gemma_raw) == "Hello from Gemma!"

    chatml_raw = "<|im_start|>assistant\nHello from Qwen.<|im_end|>"
    assert llm_pipeline.clean_llm_response(chatml_raw) == "Hello from Qwen."


def test_build_llm_options_defaults_and_optional_keys():
    prompt, opts = llm_pipeline.build_llm_options({})
    assert prompt == "You are a helpful voice assistant."
    assert opts == {
        "num_predict": 500,
        "temperature": 0.7,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "top_k": 20,
    }
    assert "min_p" not in opts
    assert "num_ctx" not in opts
    assert "num_batch" not in opts


def test_format_gemma_prompt_and_extract_chunk_text():
    formatted = llm_pipeline.format_gemma_prompt("Be concise.", "Hi")
    assert "<start_of_turn>system\nBe concise.<end_of_turn>" in formatted
    assert "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n" in formatted

    assert llm_pipeline.extract_chunk_text({"message": {"content": "chat_tok"}}) == "chat_tok"
    assert llm_pipeline.extract_chunk_text({"message": {"content": None}}) == ""
    assert (
        llm_pipeline.extract_chunk_text(
            SimpleNamespace(message=SimpleNamespace(content="chat_obj"))
        )
        == "chat_obj"
    )
    assert llm_pipeline.extract_chunk_text({"response": "tok"}) == "tok"
    assert llm_pipeline.extract_chunk_text({"response": None}) == ""
    assert llm_pipeline.extract_chunk_text(SimpleNamespace(response="obj")) == "obj"
    assert llm_pipeline.extract_chunk_text(SimpleNamespace()) == ""

    msgs = llm_pipeline.build_chat_messages("Be concise.", "Hi")
    assert msgs == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
    ]


def test_split_buffered_sentences():
    # Incomplete sentence stays buffered
    emitted, rem, stopped = llm_pipeline.split_buffered_sentences("Hello world")
    assert emitted == []
    assert rem == "Hello world"
    assert stopped is False

    # Multiple sentence boundaries + remainder
    emitted, rem, stopped = llm_pipeline.split_buffered_sentences("One! Two? Three")
    assert emitted == ["One!", "Two?"]
    assert rem == "Three"
    assert stopped is False

    # Newline boundary
    emitted, rem, stopped = llm_pipeline.split_buffered_sentences("First line\nSecond")
    assert emitted == ["First line"]
    assert rem == "Second"
    assert stopped is False

    # Follow-up question triggers stop
    emitted, rem, stopped = llm_pipeline.split_buffered_sentences("Final answer.\nQ: Another?")
    assert emitted == []
    assert rem == "Final answer."
    assert stopped is True


def test_select_available_model_and_next_model_in_cycle():
    assert llm_pipeline.select_available_model("m1", ["m1", "m2"]) == ("m1", False)
    assert llm_pipeline.select_available_model("missing", ["m1", "m2"]) == ("m1", True)
    with pytest.raises(RuntimeError, match="No Ollama models available"):
        llm_pipeline.select_available_model("m1", [])

    assert llm_pipeline.next_model_in_cycle("m1:latest", ["m1:latest"]) is None
    assert llm_pipeline.next_model_in_cycle("m1:latest", ["m1:latest", "m2:q4"]) == (
        "m2:q4",
        "m2",
    )
    # Wraps around to index 0
    assert llm_pipeline.next_model_in_cycle("m2:q4", ["m1:latest", "m2:q4"]) == (
        "m1:latest",
        "m1",
    )
    # Unknown current model safely selects index 0
    assert llm_pipeline.next_model_in_cycle("gone", ["a:1", "b:2"]) == ("a:1", "a")


def test_stream_llm_sentences_handles_object_chunks_and_mid_stream_error():
    spoken: list[str] = []

    async def on_sentence(s: str):
        spoken.append(s)

    def flaky_stream(**kwargs):
        yield SimpleNamespace(message=SimpleNamespace(content="First sentence. "))
        yield SimpleNamespace(message=SimpleNamespace(content=""))
        raise RuntimeError("connection reset")

    client = MagicMock()
    client.chat.side_effect = flaky_stream

    full = asyncio.run(
        llm_pipeline.stream_llm_sentences(
            ollama_client=client,
            model="gemma2:2b",
            prompt="p",
            options={},
            on_sentence=on_sentence,
            messages=[{"role": "user", "content": "p"}],
        )
    )
    # Because a sentence was already emitted, no fallback error sentence is appended
    assert spoken == ["First sentence."]
    assert full == "First sentence."
    client.chat.assert_called_once()


def test_stream_llm_sentences_times_out_promptly_on_hung_stream():
    async def on_sentence(_s: str):
        pass

    def hung_stream(**kwargs):
        time.sleep(0.4)
        yield {"message": {"content": "Too late."}}

    client = MagicMock()
    client.chat.side_effect = hung_stream

    async def measure():
        start = time.monotonic()
        with pytest.raises(asyncio.TimeoutError):
            await llm_pipeline.stream_llm_sentences(
                ollama_client=client,
                model="gemma2:2b",
                prompt="p",
                options={},
                on_sentence=on_sentence,
                llm_timeout=0.05,
            )
        return time.monotonic() - start

    elapsed = asyncio.run(measure())
    assert elapsed < 0.25


# ---------------------------------------------------------------------------
# audio_playback
# ---------------------------------------------------------------------------


def test_normalize_and_quantize_pcm16():
    empty = audio_playback.normalize_and_quantize_pcm16(np.array([], dtype=np.float32))
    assert empty.dtype == np.int16 and empty.size == 0

    # Quiet audio is NOT boosted
    quiet = audio_playback.normalize_and_quantize_pcm16(np.array([0.5, -0.25], dtype=np.float32))
    assert quiet.dtype == np.int16
    assert int(quiet[0]) == int(0.5 * 32767)
    assert int(quiet[1]) == int(-0.25 * 32767)

    # Clipping audio IS normalized down to [-1, 1]
    clipping = audio_playback.normalize_and_quantize_pcm16(np.array([4.0, -2.0], dtype=np.float32))
    assert int(clipping[0]) == 32767
    assert int(clipping[1]) == int(-0.5 * 32767)


def test_cleanup_temp_file_handles_existing_and_missing(tmp_path: Path):
    f = tmp_path / "temp.wav"
    f.write_bytes(b"123")
    audio_playback.cleanup_temp_file(str(f))
    assert not f.exists()
    # Missing file does not raise
    audio_playback.cleanup_temp_file(str(f))


def test_synthesize_and_play_with_waveform_happy_path(monkeypatch, tmp_path: Path):
    tts_mgr = MagicMock()
    tts_mgr.generate_speech = AsyncMock(
        return_value=(np.array([0.5, -0.5], dtype=np.float32), 24000)
    )

    events: list[str] = []
    led_mgr = MagicMock()
    led_mgr.show_speaking_with_waveform = AsyncMock(
        side_effect=lambda p: events.append(f"led:{p}")
    )

    fake_wav = tmp_path / "wave.wav"
    fake_wav.write_bytes(b"RIFF")

    captured_sr = {}

    def fake_write(data, sample_rate=22050):
        captured_sr["sr"] = sample_rate
        return str(fake_wav)

    monkeypatch.setattr(audio_playback, "write_wav_temp_file", fake_write)

    async def fake_play(path, device=audio_playback.DEFAULT_ALSA_DEVICE):
        events.append(f"aplay:{path}:{device}")
        return 0

    monkeypatch.setattr(audio_playback, "play_wav_file", fake_play)

    stats = {"avg_tts_time": 0.0, "successful_queries": 0}
    asyncio.run(
        audio_playback.synthesize_and_play_with_waveform(
            tts_manager=tts_mgr,
            led_manager=led_mgr,
            text="Hello world",
            stats=stats,
            device="plughw:1,0",
        )
    )
    assert captured_sr["sr"] == 24000
    assert events == [f"led:{fake_wav}", f"aplay:{fake_wav}:plughw:1,0"]
    assert not fake_wav.exists()
    assert stats["avg_tts_time"] >= 0.0


def test_synthesize_and_play_with_waveform_stops_led_task_before_cleanup(
    monkeypatch, tmp_path: Path
):
    fake_wav = tmp_path / "wave_race.wav"
    fake_wav.write_bytes(b"RIFF")

    tts_mgr = MagicMock()
    tts_mgr.generate_speech = AsyncMock(
        return_value=(np.array([0.2, -0.2], dtype=np.float32), 22050)
    )
    monkeypatch.setattr(
        audio_playback, "write_wav_temp_file", lambda data, sample_rate=22050: str(fake_wav)
    )

    events: list[str] = []

    class FakeLEDManager:
        def __init__(self):
            self.current_animation_task = None

        async def show_speaking_with_waveform(self, path):
            async def anim():
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    events.append("anim_cancelled")
                    raise

            self.current_animation_task = asyncio.create_task(anim())

        async def stop_animation(self):
            if self.current_animation_task and not self.current_animation_task.done():
                self.current_animation_task.cancel()
                try:
                    await self.current_animation_task
                except asyncio.CancelledError:
                    pass
            events.append("anim_stopped")

        async def show_speaking(self):
            pass

    led_mgr = FakeLEDManager()

    async def fake_play(path, device=audio_playback.DEFAULT_ALSA_DEVICE):
        await asyncio.sleep(0)  # allow animation task to start running
        events.append("aplay_done")
        return 0

    monkeypatch.setattr(audio_playback, "play_wav_file", fake_play)

    orig_cleanup = audio_playback.cleanup_temp_file

    def tracked_cleanup(path: str):
        assert led_mgr.current_animation_task is not None
        assert led_mgr.current_animation_task.done()
        events.append("cleanup")
        orig_cleanup(path)

    monkeypatch.setattr(audio_playback, "cleanup_temp_file", tracked_cleanup)

    stats = {"avg_tts_time": 0.0, "successful_queries": 0}
    asyncio.run(
        audio_playback.synthesize_and_play_with_waveform(
            tts_manager=tts_mgr,
            led_manager=led_mgr,
            text="Hello",
            stats=stats,
        )
    )
    assert events == ["aplay_done", "anim_cancelled", "anim_stopped", "cleanup"]
    assert not fake_wav.exists()


def test_play_wav_file_terminates_aplay_on_cancellation(monkeypatch):
    fake_proc = MagicMock()
    fake_proc.returncode = None
    fake_proc.terminate = MagicMock()
    fake_proc.kill = MagicMock()
    fake_proc.wait = AsyncMock(side_effect=[asyncio.CancelledError(), 0])

    monkeypatch.setattr(
        asyncio, "create_subprocess_exec", AsyncMock(return_value=fake_proc)
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(audio_playback.play_wav_file("/tmp/test.wav", device="plughw:2,0"))

    fake_proc.terminate.assert_called_once()


# ---------------------------------------------------------------------------
# voice_commands & compatibility re-exports
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        ("Please SWAP MODEL now", "swap_model"),
        ("switch model", "swap_model"),
        ("can you change model?", "swap_model"),
        ("Check Temperature please", "check_temperature"),
        ("check memory", "check_memory"),
        ("tell me about Mars", None),
    ],
)
def test_match_voice_command(transcript: str, expected: str | None):
    assert voice_commands.match_voice_command(transcript) == expected


def test_format_voice_command_responses():
    assert (
        voice_commands.format_temperature_response(45.67)
        == "CPU temperature is 45.7 degrees Celsius"
    )
    assert (
        voice_commands.format_memory_response(62.34, 1536 * 1024**2)
        == "Memory usage is 62.3 percent, 1536 megabytes available"
    )


def test_voice_ai_assistant_reexports_all_compatibility_symbols():
    for symbol in (
        "PROJECT_ROOT",
        "CONFIG_FILE",
        "AudioChunk",
        "STTResult",
        "VoiceAIAssistant",
        "main",
        "clean_llm_response",
        "build_llm_options",
        "split_buffered_sentences",
        "normalize_and_quantize_pcm16",
        "match_voice_command",
        "load_config",
    ):
        assert hasattr(va_mod, symbol), f"Missing re-export: {symbol}"


# ---------------------------------------------------------------------------
# Package-mode imports, temp-file cleanup, and monkeypatch hooks
# ---------------------------------------------------------------------------


def test_package_mode_imports_succeed_without_src_on_sys_path():
    repo_root = Path(__file__).resolve().parent.parent
    script = (
        "import sys, types\n"
        "from pathlib import Path\n"
        "from unittest.mock import MagicMock\n"
        f"repo_root = Path({str(repo_root)!r}).resolve()\n"
        "src_dir = (repo_root / 'src').resolve()\n"
        "sys.path = [p for p in sys.path if not p or Path(p).resolve() != src_dir]\n"
        "sys.path.insert(0, str(repo_root))\n"
        "for name in ('board', 'digitalio', 'adafruit_debouncer', 'adafruit_dotstar',\n"
        "             'pyaudio', 'sounddevice', 'soundfile', 'onnx_asr', 'ollama'):\n"
        "    mod = types.ModuleType(name)\n"
        "    if name == 'adafruit_debouncer':\n"
        "        mod.Debouncer = MagicMock\n"
        "    if name == 'pyaudio':\n"
        "        mod.paInt16 = 8\n"
        "    sys.modules[name] = mod\n"
        "from src.audio_playback import normalize_and_quantize_pcm16\n"
        "from src.voice_commands import match_voice_command\n"
        "from src.voice_ai_assistant import VoiceAIAssistant\n"
        "assert callable(normalize_and_quantize_pcm16)\n"
        "assert match_voice_command('switch model') == 'swap_model'\n"
        "assert VoiceAIAssistant is not None\n"
        "assert all(Path(p).resolve() != src_dir for p in sys.path if p)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"


def test_write_wav_temp_file_closes_before_write_and_cleans_up_on_sf_error(
    monkeypatch, tmp_path: Path
):
    wav_path = tmp_path / "failing_tts.wav"
    state = {"closed": False, "closed_before_write": False}

    class TrackedTempFile:
        name = str(wav_path)

        def __enter__(self):
            wav_path.write_bytes(b"")
            return self

        def __exit__(self, *args):
            state["closed"] = True

    def failing_write(path, data, samplerate):
        state["closed_before_write"] = state["closed"]
        raise RuntimeError("sf.write failed")

    monkeypatch.setattr(audio_playback.tempfile, "NamedTemporaryFile", lambda **kw: TrackedTempFile())
    monkeypatch.setattr(audio_playback.sf, "write", failing_write)

    with pytest.raises(RuntimeError, match="sf.write failed"):
        audio_playback.write_wav_temp_file(np.array([0, 100], dtype=np.int16))

    assert state["closed_before_write"] is True
    assert not wav_path.exists()


def test_record_audio_sync_cleans_up_temp_file_on_sf_write_error(monkeypatch, tmp_path: Path):
    stream = MagicMock()
    stream.read.return_value = np.full(16, 2000, dtype=np.int16).tobytes()
    fake_audio = MagicMock()
    fake_audio.open.return_value = stream

    immediate_stop = threading.Event()
    immediate_stop.set()

    wav_path = tmp_path / "failing_rec.wav"

    class TempFileInTmp:
        name = str(wav_path)

        def __enter__(self):
            wav_path.write_bytes(b"")
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(audio_pipeline.tempfile, "NamedTemporaryFile", lambda **kw: TempFileInTmp())
    monkeypatch.setattr(
        audio_pipeline.sf, "write", MagicMock(side_effect=RuntimeError("disk full"))
    )

    with pytest.raises(RuntimeError, match="disk full"):
        audio_pipeline.record_audio_sync(
            audio=fake_audio,
            stop_event=immediate_stop,
            audio_config={
                "sample_rate": 16000,
                "channels": 1,
                "chunk_size": 16,
                "max_record_duration": 5,
            },
        )

    assert not wav_path.exists()
    stream.stop_stream.assert_called_once()
    stream.close.assert_called_once()


def test_playback_and_stt_clean_up_temp_files_on_cancelled_error(monkeypatch, tmp_path: Path):
    # 1. synthesize_and_play
    wav1 = tmp_path / "cancel_play.wav"
    wav1.write_bytes(b"RIFF")
    tts_mgr = MagicMock()
    tts_mgr.generate_speech = AsyncMock(return_value=np.array([0.2, -0.2], dtype=np.float32))
    monkeypatch.setattr(audio_playback, "write_wav_temp_file", lambda data, sample_rate=22050: str(wav1))

    async def cancel_play(path, device=audio_playback.DEFAULT_ALSA_DEVICE):
        raise asyncio.CancelledError()

    monkeypatch.setattr(audio_playback, "play_wav_file", cancel_play)
    stats = {"avg_tts_time": 0.0, "avg_stt_time": 0.0, "successful_queries": 0}

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(audio_playback.synthesize_and_play(tts_mgr, "hello", stats))
    assert not wav1.exists()

    # 2. synthesize_and_play_with_waveform
    wav2 = tmp_path / "cancel_wave.wav"
    wav2.write_bytes(b"RIFF")
    led_mgr = MagicMock()
    led_mgr.show_speaking_with_waveform = AsyncMock()
    monkeypatch.setattr(audio_playback, "write_wav_temp_file", lambda data, sample_rate=22050: str(wav2))

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            audio_playback.synthesize_and_play_with_waveform(tts_mgr, led_mgr, "hello", stats)
        )
    assert not wav2.exists()

    # 3. process_stt
    wav3 = tmp_path / "cancel_stt.wav"
    wav3.write_bytes(b"RIFF")
    stt_model = MagicMock()

    async def cancel_to_thread(fn, *args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(audio_pipeline.asyncio, "to_thread", cancel_to_thread)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(audio_pipeline.process_stt(stt_model, str(wav3), stats))
    assert not wav3.exists()


def test_voice_ai_assistant_honors_monkeypatched_project_root_and_greetings(
    monkeypatch, tmp_path: Path
):
    monkeypatch.setattr(va_mod, "PROJECT_ROOT", tmp_path)
    assistant = object.__new__(va_mod.VoiceAIAssistant)
    assistant.config = {"logging": {"level": "INFO"}}

    try:
        logger = assistant._setup_logging()
        assert isinstance(logger, logging.Logger)
        assert (tmp_path / "logs").is_dir()
        assert (tmp_path / "logs" / "voice_ai.log").exists()
    finally:
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            if isinstance(handler, logging.FileHandler) and str(tmp_path) in handler.baseFilename:
                handler.close()
                root_logger.removeHandler(handler)

    monkeypatch.setattr(va_mod, "get_glados_greeting", lambda: "Testing. Testing. Custom GLaDOS.")
    monkeypatch.setattr(va_mod, "get_mixed_greeting", lambda: "Custom mixed greeting.")

    assistant.greeting_mode = "glados"
    assert assistant._get_startup_greeting() == "Testing. Testing. Custom GLaDOS."

    assistant.greeting_mode = "mixed"
    assert assistant._get_startup_greeting() == "Custom mixed greeting."
