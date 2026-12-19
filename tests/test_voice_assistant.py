"""Tests for src/voice_ai_assistant.py state machine, routing, streaming, and helpers."""
from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

import audio_playback
import voice_ai_assistant as va_mod
from voice_ai_assistant import STTResult, VoiceAIAssistant


@pytest.fixture
def assistant(config_path: Path, monkeypatch) -> VoiceAIAssistant:
    """Create a VoiceAIAssistant with mocked GPIO, audio, LEDs, Ollama, and non-file logging."""
    monkeypatch.setattr(
        VoiceAIAssistant,
        "_setup_logging",
        lambda self: logging.getLogger("test.voice_ai_assistant"),
    )

    fake_ollama = MagicMock()
    monkeypatch.setattr(va_mod.ollama, "Client", MagicMock(return_value=fake_ollama))

    fake_audio = MagicMock()
    monkeypatch.setattr(va_mod.pyaudio, "PyAudio", MagicMock(return_value=fake_audio))

    a = VoiceAIAssistant(config_path=str(config_path))
    a.led_manager = MagicMock()
    a.led_manager.show_startup = AsyncMock()
    a.led_manager.show_idle = AsyncMock()
    a.led_manager.show_listening = AsyncMock()
    a.led_manager.show_thinking = AsyncMock()
    a.led_manager.show_speaking = AsyncMock()
    a.led_manager.show_speaking_with_waveform = AsyncMock()
    a.led_manager.cleanup = MagicMock()

    a.tts_manager = MagicMock()
    a.tts_manager.generate_speech = AsyncMock(
        return_value=(np.array([0.2, -0.2], dtype=np.float32), 22050)
    )
    a.tts_manager.get_engine_info.return_value = {"engine": "piper", "voice": "glados"}
    return a


# ---------------------------------------------------------------------------
# Greeting mode & LLM text cleanup / option building
# ---------------------------------------------------------------------------


def test_greeting_modes(assistant: VoiceAIAssistant):
    for mode in ("mixed", "time_aware", "glados", "random"):
        assistant.set_greeting_mode(mode)
        greeting = assistant._get_startup_greeting()
        assert isinstance(greeting, str) and len(greeting) > 0


def test_clean_llm_response_strips_prefix_artifacts_and_followup_questions(assistant: VoiceAIAssistant):
    qa_raw = "  A: The sky is blue.\n\nBecause of Rayleigh scattering.<|eot_id|>\nQ: Next question?"
    assert assistant._clean_llm_response(qa_raw) == "The sky is blue.\nBecause of Rayleigh scattering."

    llama_raw = (
        "<|begin_of_text|><|start_header_id|>assistant<|end_header_id|>"
        "Hello from Llama.<|eot_id|>"
    )
    assert assistant._clean_llm_response(llama_raw) == "Hello from Llama."


def test_build_llm_options_reflects_config(assistant: VoiceAIAssistant):
    prompt, opts = assistant._build_llm_options()
    assert "helpful voice assistant" in prompt
    assert opts["num_predict"] == 500
    assert opts["temperature"] == pytest.approx(0.1)
    assert opts["top_p"] == pytest.approx(0.95)
    assert opts["top_k"] == 20
    assert opts["min_p"] == pytest.approx(0.0)
    assert opts["repeat_penalty"] == pytest.approx(1.1)
    assert opts["num_ctx"] == 1024
    assert opts["num_batch"] == 4


# ---------------------------------------------------------------------------
# Ollama validation & voice commands
# ---------------------------------------------------------------------------


def test_validate_ollama_connection_exact_fallback_and_empty(assistant: VoiceAIAssistant):
    # Exact match keeps configured default model
    default_model = assistant.current_llm_model
    assistant.ollama_client.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model=default_model), SimpleNamespace(model="llama3:8b")]
    )
    asyncio.run(assistant._validate_ollama_connection())
    assert assistant.current_llm_model == default_model

    # Missing default falls back to first available model
    assistant.ollama_client.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model="qwen2.5:3b")]
    )
    asyncio.run(assistant._validate_ollama_connection())
    assert assistant.current_llm_model == "qwen2.5:3b"

    # Empty list raises
    assistant.ollama_client.list.return_value = SimpleNamespace(models=[])
    with pytest.raises(Exception, match="No Ollama models available"):
        asyncio.run(assistant._validate_ollama_connection())


def test_voice_command_swap_model_cycles_and_handles_single_model(assistant: VoiceAIAssistant):
    spoken: list[str] = []
    assistant._synthesize_and_play = AsyncMock(side_effect=lambda txt: spoken.append(txt))

    assistant.current_llm_model = "gemma2:2b"
    assistant.ollama_client.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model="gemma2:2b"), SimpleNamespace(model="phi3:mini")]
    )

    handled = asyncio.run(assistant._handle_voice_commands("Please swap model now"))
    assert handled is True
    assert assistant.current_llm_model == "phi3:mini"
    assert spoken[-1] == "Switched to phi3 model"

    # Only one model available
    assistant.ollama_client.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model="phi3:mini")]
    )
    handled2 = asyncio.run(assistant._handle_voice_commands("switch model"))
    assert handled2 is True
    assert "Only one model is available" in spoken[-1]


def test_voice_commands_temperature_memory_and_passthrough(assistant: VoiceAIAssistant, monkeypatch):
    spoken: list[str] = []
    assistant._synthesize_and_play = AsyncMock(side_effect=lambda txt: spoken.append(txt))

    monkeypatch.setattr(assistant, "_get_cpu_temperature", lambda: 52.34)
    assert asyncio.run(assistant._handle_voice_commands("check temperature")) is True
    assert "52.3 degrees Celsius" in spoken[-1]

    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(percent=42.5, available=2048 * 1024**2)
    )
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    assert asyncio.run(assistant._handle_voice_commands("check memory")) is True
    assert "42.5 percent" in spoken[-1]
    assert "2048 megabytes" in spoken[-1]

    # Regular query is not consumed as a voice command
    assert asyncio.run(assistant._handle_voice_commands("What is the capital of France?")) is False


def test_get_cpu_temperature_parses_thermal_zone_and_handles_missing(
    assistant: VoiceAIAssistant, monkeypatch, tmp_path: Path
):
    thermal = tmp_path / "temp"
    thermal.write_text("48750\n", encoding="utf-8")

    real_open = open

    def fake_open(path, *args, **kwargs):
        if str(path) == "/sys/class/thermal/thermal_zone0/temp":
            return real_open(thermal, *args, **kwargs)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    assert assistant._get_cpu_temperature() == pytest.approx(48.75)

    def missing_open(path, *args, **kwargs):
        raise FileNotFoundError(path)

    monkeypatch.setattr("builtins.open", missing_open)
    assert assistant._get_cpu_temperature() == 0.0


# ---------------------------------------------------------------------------
# STT, LLM streaming, TTS playback, and button-press state machine
# ---------------------------------------------------------------------------


def test_process_stt_transcribes_and_cleans_up_temp_file(assistant: VoiceAIAssistant, tmp_path: Path):
    wav = tmp_path / "input.wav"
    wav.write_bytes(b"RIFF")

    assistant.stt_model = MagicMock()
    assistant.stt_model.recognize.return_value = "hello assistant"

    res = asyncio.run(assistant._process_stt(str(wav)))
    assert isinstance(res, STTResult)
    assert res.text == "hello assistant"
    assert res.confidence == 1.0
    assert not wav.exists()

    # Temp file is also removed if STT raises
    wav2 = tmp_path / "input2.wav"
    wav2.write_bytes(b"RIFF")
    assistant.stt_model.recognize.side_effect = RuntimeError("onnx error")
    with pytest.raises(RuntimeError, match="onnx error"):
        asyncio.run(assistant._process_stt(str(wav2)))
    assert not wav2.exists()


def test_process_llm_success_and_error_fallback(assistant: VoiceAIAssistant):
    assistant.ollama_client.chat.return_value = {
        "message": {"content": "A: Forty-two.<|eot_id|>"}
    }
    reply = asyncio.run(assistant._process_llm("What is the answer?"))
    assert reply == "Forty-two."
    assistant.led_manager.show_thinking.assert_awaited()

    assistant.ollama_client.chat.side_effect = ConnectionError("ollama down")
    fallback = asyncio.run(assistant._process_llm("Hello"))
    assert "sorry" in fallback.lower()


def test_stream_llm_and_speak_splits_sentences_and_stops_at_new_question(assistant: VoiceAIAssistant):
    spoken: list[str] = []
    assistant._synthesize_and_play_with_waveform = AsyncMock(
        side_effect=lambda s: spoken.append(s)
    )

    chunks = [
        {"message": {"content": "Hello there! "}},
        {"message": {"content": "How can I help? "}},
        {"message": {"content": "Let's begin.\nQ: Ignored follow-up"}},
    ]
    assistant.ollama_client.chat.return_value = iter(chunks)

    full = asyncio.run(assistant._stream_llm_and_speak("hi"))
    assert spoken == ["Hello there!", "How can I help?", "Let's begin."]
    assert full == "Hello there! How can I help? Let's begin."
    assistant.led_manager.show_thinking.assert_awaited_once()


def test_stream_llm_and_speak_emits_error_sentence_on_failure(assistant: VoiceAIAssistant):
    spoken: list[str] = []
    assistant._synthesize_and_play_with_waveform = AsyncMock(
        side_effect=lambda s: spoken.append(s)
    )
    assistant.ollama_client.chat.side_effect = RuntimeError("stream died")

    asyncio.run(assistant._stream_llm_and_speak("hi"))
    assert len(spoken) == 1
    assert "sorry" in spoken[0].lower()


def test_handle_button_press_reentrancy_empty_command_success_and_error(assistant: VoiceAIAssistant):
    # 1. Re-entrancy guard when already processing
    assistant.is_processing = True
    assistant._record_audio = AsyncMock()
    asyncio.run(assistant._handle_button_press())
    assistant._record_audio.assert_not_awaited()
    assistant.is_processing = False

    # 2. Empty transcript returns early and restores idle LEDs
    assistant._record_audio = AsyncMock(return_value="/tmp/a.wav")
    assistant._process_stt = AsyncMock(return_value=STTResult("   ", 1.0, 0.1))
    assistant._stream_llm_and_speak = AsyncMock()
    asyncio.run(assistant._handle_button_press())
    assistant._stream_llm_and_speak.assert_not_awaited()
    assert assistant.is_processing is False
    assistant.led_manager.show_idle.assert_awaited()

    # 3. Voice command short-circuits LLM streaming
    assistant._process_stt = AsyncMock(return_value=STTResult("check temperature", 1.0, 0.1))
    assistant._handle_voice_commands = AsyncMock(return_value=True)
    asyncio.run(assistant._handle_button_press())
    assistant._stream_llm_and_speak.assert_not_awaited()
    assert assistant.is_processing is False

    # 4. Full happy path increments successful_queries
    assistant._process_stt = AsyncMock(return_value=STTResult("Tell me a joke", 1.0, 0.1))
    assistant._handle_voice_commands = AsyncMock(return_value=False)
    asyncio.run(assistant._handle_button_press())
    assistant._stream_llm_and_speak.assert_awaited_once_with("Tell me a joke")
    assert assistant.stats["successful_queries"] == 1
    assert assistant.is_processing is False

    # 5. Failure increments failed_queries and still resets processing + LEDs
    assistant._record_audio = AsyncMock(side_effect=RuntimeError("mic unplugged"))
    asyncio.run(assistant._handle_button_press())
    assert assistant.stats["failed_queries"] == 1
    assert assistant.is_processing is False


def test_synthesize_and_play_normalizes_clipping_and_invokes_aplay(
    assistant: VoiceAIAssistant, monkeypatch, tmp_path: Path
):
    # Audio exceeding [-1, 1] must be normalized before int16 conversion,
    # and returned TTS sample rate + configured ALSA audio_device must be used.
    assistant.config["hardware"]["voice_bonnet"]["audio_device"] = "plughw:1,0"
    assistant.tts_manager.generate_speech = AsyncMock(
        return_value=(np.array([2.0, -1.0, 0.5], dtype=np.float32), 24000)
    )

    written: dict = {}

    def fake_sf_write(path, data, samplerate):
        written["path"] = path
        written["data"] = data.copy()
        written["samplerate"] = samplerate

    monkeypatch.setattr(va_mod.sf, "write", fake_sf_write)

    fake_wav = tmp_path / "play.wav"
    fake_wav.write_bytes(b"")

    class ClosedTempFile:
        name = str(fake_wav)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(
        va_mod.tempfile, "NamedTemporaryFile", lambda **kwargs: ClosedTempFile()
    )

    fake_proc = MagicMock()
    fake_proc.wait = AsyncMock(return_value=0)
    exec_mock = AsyncMock(return_value=fake_proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", exec_mock)

    asyncio.run(assistant._synthesize_and_play("Test audio"))

    assert written["samplerate"] == 24000
    assert written["data"].dtype == np.int16
    assert int(written["data"][0]) == 32767  # normalized from 2.0 -> 1.0
    assert exec_mock.call_args.args[:3] == ("aplay", "-D", "plughw:1,0")
    assert not fake_wav.exists()


def test_synthesize_and_play_with_waveform_fallback_on_error(
    assistant: VoiceAIAssistant, monkeypatch
):
    assistant.tts_manager.generate_speech = AsyncMock(side_effect=RuntimeError("tts crash"))
    sleep_mock = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep_mock)

    asyncio.run(assistant._synthesize_and_play_with_waveform("Hello"))
    assistant.led_manager.show_speaking.assert_awaited_once()
    sleep_mock.assert_awaited_once()


def test_run_loop_debouncer_stop_event_no_cross_thread_button_update(
    assistant: VoiceAIAssistant, monkeypatch, tmp_path: Path
):
    """Main asyncio loop sets stop_event on button.rose; worker thread never calls button.update()."""
    main_thread_id = threading.get_ident()
    update_threads: list[int] = []
    worker_observed_stop = {"set": False}

    class TrackedButton:
        def __init__(self):
            self.fell = False
            self.rose = False
            self.tick = 0

        def update(self):
            update_threads.append(threading.get_ident())
            self.tick += 1
            if self.tick == 1:
                self.fell = True
                self.rose = False
            elif self.tick == 2:
                self.fell = False
                self.rose = True
            elif self.tick == 3:
                self.fell = False
                self.rose = False
            else:
                raise KeyboardInterrupt()

    assistant.button = TrackedButton()
    assistant.led_manager.show_success = AsyncMock()

    out_wav = tmp_path / "rec.wav"
    out_wav.write_bytes(b"RIFF")

    def fake_record_audio_sync(**kwargs):
        stop_event = kwargs["stop_event"]
        assert isinstance(stop_event, threading.Event)
        # Wait until main loop sets stop_event via button.rose
        worker_observed_stop["set"] = stop_event.wait(timeout=1.0)
        return str(out_wav)

    monkeypatch.setattr(va_mod, "record_audio_sync", fake_record_audio_sync)
    assistant._process_stt = AsyncMock(return_value=STTResult("", 1.0, 0.01))

    asyncio.run(assistant.run())

    assert worker_observed_stop["set"] is True
    assert len(update_threads) >= 3
    assert all(tid == main_thread_id for tid in update_threads)


def test_pipeline_timeouts_stt_llm_tts_and_total(
    assistant: VoiceAIAssistant, monkeypatch, tmp_path: Path
):
    # 1. stt_timeout
    assistant.config["pipeline"] = {
        "stt_timeout": 0.05,
        "llm_timeout": 0.05,
        "tts_timeout": 0.05,
        "total_timeout": 5.0,
    }
    wav = tmp_path / "stt_timeout.wav"
    wav.write_bytes(b"RIFF")
    assistant._record_audio = AsyncMock(return_value=str(wav))
    assistant.stt_model = MagicMock()
    assistant.stt_model.recognize.side_effect = lambda _f: time.sleep(0.3)

    asyncio.run(assistant._handle_button_press())
    assert assistant.stats["failed_queries"] == 1
    assert not wav.exists()

    # 2. llm_timeout
    assistant._process_stt = AsyncMock(return_value=STTResult("hello", 1.0, 0.01))
    assistant.ollama_client.chat.side_effect = lambda **kw: (
        time.sleep(0.3),
        iter([]),
    )[1]
    asyncio.run(assistant._handle_button_press())
    assert assistant.stats["failed_queries"] == 2

    # 3. tts_timeout
    assistant.ollama_client.chat.side_effect = None
    assistant.ollama_client.chat.return_value = iter(
        [{"message": {"content": "Hello world."}}]
    )

    async def slow_tts(_text):
        await asyncio.sleep(0.3)
        return np.array([0.1, -0.1], dtype=np.float32), 22050

    assistant.tts_manager.generate_speech = AsyncMock(side_effect=slow_tts)
    asyncio.run(assistant._handle_button_press())
    assert assistant.stats["failed_queries"] == 3

    # 4. total_timeout
    assistant.config["pipeline"]["total_timeout"] = 0.05

    async def slow_record():
        await asyncio.sleep(0.3)
        return str(wav)

    assistant._record_audio = AsyncMock(side_effect=slow_record)
    asyncio.run(assistant._handle_button_press())
    assert assistant.stats["failed_queries"] == 4
    assert assistant.is_processing is False


def test_button_barge_in_cancels_active_speech_and_cleans_up(
    assistant: VoiceAIAssistant, monkeypatch, tmp_path: Path
):
    """Pressing button while speaking cancels active TTS/stream cleanly without failing query."""
    assistant._record_audio = AsyncMock(return_value=str(tmp_path / "in.wav"))
    assistant._process_stt = AsyncMock(return_value=STTResult("Tell me a story", 1.0, 0.01))

    assistant.ollama_client.chat.return_value = iter(
        [
            {"message": {"content": "First sentence. "}},
            {"message": {"content": "Second sentence."}},
        ]
    )

    created_wavs: list[Path] = []
    idx = {"n": 0}

    def fake_write_wav(data, sample_rate=22050):
        idx["n"] += 1
        p = tmp_path / f"tts_{idx['n']}.wav"
        p.write_bytes(b"RIFF")
        created_wavs.append(p)
        return str(p)

    monkeypatch.setattr(audio_playback, "write_wav_temp_file", fake_write_wav)

    play_started = asyncio.Event()

    async def blocking_play(path, device=audio_playback.DEFAULT_ALSA_DEVICE):
        play_started.set()
        await asyncio.sleep(10)
        return 0

    monkeypatch.setattr(audio_playback, "play_wav_file", blocking_play)

    # Exercise barge-in triggered through main run() loop button.fell while speaking
    class BargeInButton:
        def __init__(self):
            self.fell = False
            self.rose = False
            self.stage = 0

        def update(self):
            self.fell = False
            self.rose = False
            if self.stage == 0:
                self.fell = True
                self.stage = 1
            elif self.stage == 1 and assistant.is_speaking and play_started.is_set():
                self.fell = True
                self.stage = 2
            elif self.stage == 2 and not assistant.is_processing:
                raise KeyboardInterrupt()

    assistant.button = BargeInButton()
    assistant.led_manager.show_success = AsyncMock()

    asyncio.run(assistant.run())

    assert assistant.stats["button_presses"] == 2
    assert assistant.is_speaking is False
    assert assistant.is_processing is False
    assert assistant.stats["failed_queries"] == 0
    assert assistant.stats["successful_queries"] == 0
    assistant.led_manager.show_idle.assert_awaited()
    assert len(created_wavs) >= 1
    assert all(not p.exists() for p in created_wavs)


def test_stream_llm_decoupled_synthesis_playback_and_avg_tts_time(
    assistant: VoiceAIAssistant, monkeypatch, tmp_path: Path
):
    """Sentence N+1 synthesizes while sentence N plays, and avg_tts_time accumulates per query."""
    timeline: list[str] = []
    play_gate = asyncio.Event()
    synth_calls = {"n": 0}

    # Patch audio_playback.synthesize_to_wav and play_wav_with_waveform timing deterministically
    # while keeping real decoupled synthesis/playback concurrency!
    async def tracked_generate_speech(text: str):
        synth_calls["n"] += 1
        timeline.append(f"synth_start:{text}")
        if synth_calls["n"] in (2, 4):
            # Signal when second sentence of each query starts synthesizing
            play_gate.set()
        await asyncio.sleep(0.02)
        timeline.append(f"synth_end:{text}")
        return np.array([0.2, -0.2], dtype=np.float32), 24000

    assistant.tts_manager.generate_speech = AsyncMock(side_effect=tracked_generate_speech)

    wav_counter = {"n": 0}

    def fake_write_wav(data, sample_rate=22050):
        assert sample_rate == 24000
        wav_counter["n"] += 1
        p = tmp_path / f"q_tts_{wav_counter['n']}.wav"
        p.write_bytes(b"RIFF")
        return str(p)

    monkeypatch.setattr(audio_playback, "write_wav_temp_file", fake_write_wav)

    async def tracked_play(path: str, device=audio_playback.DEFAULT_ALSA_DEVICE):
        name = Path(path).name
        timeline.append(f"play_start:{name}")
        if name in ("q_tts_1.wav", "q_tts_3.wav"):
            await asyncio.wait_for(play_gate.wait(), timeout=1.0)
        await asyncio.sleep(0.02)
        timeline.append(f"play_end:{name}")
        return 0

    monkeypatch.setattr(audio_playback, "play_wav_file", tracked_play)

    # Query 1: 2 sentences -> wrap synthesize_to_wav & play_wav_with_waveform to return exact durations
    orig_synth = va_mod.synthesize_to_wav
    orig_play = va_mod.play_wav_with_waveform
    synth_durations = iter([1.0, 2.0, 0.5, 1.5])
    play_durations = iter([0.5, 0.5, 0.25, 0.75])

    async def timed_synth(tts_manager, text, sample_rate=None):
        wav_path, _ = await orig_synth(tts_manager, text, sample_rate=sample_rate)
        return wav_path, next(synth_durations)

    async def timed_play(wav_path, led_manager, device=audio_playback.DEFAULT_ALSA_DEVICE, cleanup=True):
        await orig_play(wav_path, led_manager=led_manager, device=device, cleanup=cleanup)
        return next(play_durations)

    monkeypatch.setattr(va_mod, "synthesize_to_wav", timed_synth)
    monkeypatch.setattr(va_mod, "play_wav_with_waveform", timed_play)

    # Query 1: 2 sentences -> total TTS = (1.0 + 0.5) + (2.0 + 0.5) = 4.0s
    assistant.ollama_client.chat.return_value = iter(
        [
            {"message": {"content": "One. "}},
            {"message": {"content": "Two."}},
        ]
    )
    full1 = asyncio.run(assistant._stream_llm_and_speak("q1"))
    assert full1 == "One. Two."
    # Synthesis of "Two." started BEFORE playback of q_tts_1.wav ended!
    assert timeline.index("synth_start:Two.") < timeline.index("play_end:q_tts_1.wav")
    # Playback order remained strictly sequential
    assert timeline.index("play_end:q_tts_1.wav") < timeline.index("play_start:q_tts_2.wav")
    assert assistant.stats["avg_tts_time"] == pytest.approx(4.0)

    assistant.stats["successful_queries"] = 1
    play_gate.clear()

    # Query 2: 2 sentences -> total TTS = (0.5 + 0.25) + (1.5 + 0.75) = 3.0s
    assistant.ollama_client.chat.return_value = iter(
        [
            {"message": {"content": "Three. "}},
            {"message": {"content": "Four."}},
        ]
    )
    full2 = asyncio.run(assistant._stream_llm_and_speak("q2"))
    assert full2 == "Three. Four."
    # Average across Query 1 (4.0s) and Query 2 (3.0s) is 3.5s
    assert assistant.stats["avg_tts_time"] == pytest.approx(3.5)


def test_cleanup_releases_leds_and_audio(assistant: VoiceAIAssistant):
    asyncio.run(assistant._cleanup())
    assistant.led_manager.cleanup.assert_called_once()
    assistant.audio.terminate.assert_called_once()
