#!/usr/bin/env python3
"""
Raspberry Pi 5 Voice AI Assistant
Voice Bonnet → onnx-asr (INT8 Parakeet-TDT) → Ollama LLM → KittenTTS / Piper Pipeline

Performance optimized with INT8 quantized Parakeet-TDT:
- 7.77x realtime transcription on ARM SBCs
- Sub-second STT processing for most queries
- Dramatically reduced latency vs sherpa-onnx

Core pipeline responsibilities are organized into focused sibling modules:
- ``config_loader``: YAML config loading, logging setup, Pi thermal/affinity helpers
- ``audio_pipeline``: microphone capture, silence detection, and STT transcription
- ``llm_pipeline``: prompt formatting, response cleaning, model routing, streaming
- ``audio_playback``: PCM16 normalization, WAV output, and ALSA/LED playback
- ``voice_commands``: built-in voice command matching and startup greeting selection
"""
import asyncio
import logging
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Optional

if __package__ in (None, ""):
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    if _src_dir not in sys.path:
        sys.path.append(_src_dir)

import board
import digitalio
import numpy as np
import ollama
import onnx_asr
import pyaudio
import soundfile as sf
import yaml
from adafruit_debouncer import Debouncer

try:
    from .audio_pipeline import (
        AudioChunk,
        STTResult,
        compute_chunk_peak,
        compute_silence_chunk_limit,
        is_silence_chunk,
        process_stt,
        record_audio_sync,
        resolve_vad_settings,
        update_running_average,
    )
    from .audio_playback import (
        DEFAULT_ALSA_DEVICE,
        DEFAULT_PLAYBACK_SAMPLE_RATE,
        cleanup_temp_file,
        normalize_and_quantize_pcm16,
        play_wav_file,
        play_wav_with_waveform,
        synthesize_and_play,
        synthesize_and_play_with_waveform,
        synthesize_to_wav,
        write_wav_temp_file,
    )
    from .config_loader import (
        CONFIG_FILE,
        DEFAULT_CONFIG,
        PROJECT_ROOT,
        get_cpu_temperature,
        get_default_config,
        load_config,
        optimize_cpu_affinity,
        setup_logging,
    )
    from .greeting_phrases import (
        get_glados_greeting,
        get_mixed_greeting,
        get_random_greeting,
        get_time_aware_greeting,
    )
    from .led_manager_enhanced import LEDManager
    from .llm_pipeline import (
        FALLBACK_ERROR_RESPONSE,
        SENTENCE_BOUNDARY_RE,
        TEMPLATE_ARTIFACTS,
        build_chat_messages,
        build_llm_options,
        clean_llm_response,
        extract_chunk_text,
        format_gemma_prompt,
        next_model_in_cycle,
        select_available_model,
        split_buffered_sentences,
        stream_llm_sentences,
    )
    from .tts_manager import TTSManager
    from .voice_commands import (
        MODEL_SWAP_PHRASES,
        format_memory_response,
        format_temperature_response,
        match_voice_command,
        select_startup_greeting,
    )
except ImportError:
    from audio_pipeline import (
        AudioChunk,
        STTResult,
        compute_chunk_peak,
        compute_silence_chunk_limit,
        is_silence_chunk,
        process_stt,
        record_audio_sync,
        resolve_vad_settings,
        update_running_average,
    )
    from audio_playback import (
        DEFAULT_ALSA_DEVICE,
        DEFAULT_PLAYBACK_SAMPLE_RATE,
        cleanup_temp_file,
        normalize_and_quantize_pcm16,
        play_wav_file,
        play_wav_with_waveform,
        synthesize_and_play,
        synthesize_and_play_with_waveform,
        synthesize_to_wav,
        write_wav_temp_file,
    )
    from config_loader import (
        CONFIG_FILE,
        DEFAULT_CONFIG,
        PROJECT_ROOT,
        get_cpu_temperature,
        get_default_config,
        load_config,
        optimize_cpu_affinity,
        setup_logging,
    )
    from greeting_phrases import (
        get_glados_greeting,
        get_mixed_greeting,
        get_random_greeting,
        get_time_aware_greeting,
    )
    from led_manager_enhanced import LEDManager
    from llm_pipeline import (
        FALLBACK_ERROR_RESPONSE,
        SENTENCE_BOUNDARY_RE,
        TEMPLATE_ARTIFACTS,
        build_chat_messages,
        build_llm_options,
        clean_llm_response,
        extract_chunk_text,
        format_gemma_prompt,
        next_model_in_cycle,
        select_available_model,
        split_buffered_sentences,
        stream_llm_sentences,
    )
    from tts_manager import TTSManager
    from voice_commands import (
        MODEL_SWAP_PHRASES,
        format_memory_response,
        format_temperature_response,
        match_voice_command,
        select_startup_greeting,
    )

DEFAULT_STT_TIMEOUT = 10.0
DEFAULT_LLM_TIMEOUT = 10.0
DEFAULT_TTS_TIMEOUT = 10.0
DEFAULT_TOTAL_TIMEOUT = 45.0


class VoiceAIAssistant:
    """
    High-performance Voice AI Assistant optimized for Raspberry Pi 5.

    Features:
    - Ultra-fast INT8 quantized STT (7.77x realtime)
    - Dual LLM model support with voice switching
    - Real-time audio pipeline with silence detection
    - Voice Bonnet integration with debounced button
    - CPU affinity optimization for Pi 5
    """

    def __init__(self, config_path: str = str(CONFIG_FILE)):
        self.config = self._load_config(config_path)
        self.logger = self._setup_logging()

        # Core components
        self.stt_model = None
        self.tts_manager = None
        self.ollama_client = ollama.Client()
        self.current_llm_model = self.config["llm"]["default_model"]

        # LED Manager for visual feedback
        self.led_manager = LEDManager(brightness=0.2)

        # Audio setup
        self.audio = pyaudio.PyAudio()
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.is_processing = False
        self.is_speaking = False
        self._recording_stop_event = threading.Event()
        self._speech_task: Optional[asyncio.Task[Any]] = None
        self._barge_in_task: Optional[asyncio.Task[Any]] = None
        self._speech_interrupted = False
        self._suppress_tts_stats = False

        # GPIO setup for Voice Bonnet
        self.button_pin = digitalio.DigitalInOut(
            getattr(board, self.config["hardware"]["voice_bonnet"]["button_pin"])
        )
        self.button_pin.direction = digitalio.Direction.INPUT
        self.button_pin.pull = digitalio.Pull.UP
        self.button = Debouncer(self.button_pin)

        # Performance monitoring
        self.stats = {
            "button_presses": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_stt_time": 0.0,
            "avg_llm_time": 0.0,
            "avg_tts_time": 0.0,
        }

    async def initialize(self):
        """Initialize all AI components with LED startup feedback."""
        await self.led_manager.show_startup()
        self.logger.info("🚀 Initializing Voice AI Assistant...")

        initialization_tasks = [
            self._init_stt_model(),
            self._init_tts_engine(),
            self._validate_ollama_connection(),
            self._optimize_cpu_affinity(),
        ]

        try:
            await asyncio.gather(*initialization_tasks)
            self.logger.info("✅ All components initialized successfully!")
            # Play startup greeting only AFTER TTS engine is initialized
            greeting = self._get_startup_greeting()
            self.logger.info(f"🎤 Startup greeting: {greeting}")
            asyncio.create_task(self.speak_greeting(greeting))
            return True
        except Exception as e:
            self.logger.error(f"❌ Initialization failed: {e}")
            return False

    async def _init_stt_model(self):
        """Initialize onnx-asr with INT8 quantized Parakeet-TDT."""
        self.logger.info("🎤 Loading INT8 quantized Parakeet-TDT model...")

        try:
            self.stt_model = onnx_asr.load_model(
                "nemo-parakeet-tdt-0.6b-v2",
                quantization="int8",
            )
            self.logger.info("✅ onnx-asr STT model loaded (INT8 quantized)")
            self.logger.info("🎯 STT Test: Model loaded successfully")
        except Exception as e:
            self.logger.error(f"❌ Failed to load STT model: {e}")
            raise

    async def _init_tts_engine(self):
        """Initialize TTS engine based on configuration."""
        tts_engine = self.config.get("tts_engine", "kittentts")
        self.logger.info(f"🗣️ Initializing {tts_engine.upper()} TTS engine...")

        try:
            tts_voice = self.config.get("tts", {}).get("voice", "libritts_r")
            self.tts_manager = TTSManager(engine=tts_engine, voice=tts_voice)
            await self.tts_manager.initialize()
            self.tts_manager.get_engine_info()
        except Exception as e:
            self.logger.error(f"❌ Failed to initialize TTS: {e}")
            raise

    async def _validate_ollama_connection(self):
        """Test Ollama connection and ensure models are available."""
        self.logger.info("🧠 Validating Ollama LLM connection...")

        try:
            models = await asyncio.to_thread(self.ollama_client.list)
            available_models = [m.model for m in models.models]
            selected, fell_back = select_available_model(
                self.current_llm_model, available_models
            )
            if fell_back:
                self.logger.warning(f"⚠️ Default model {self.current_llm_model} not found")
                self.current_llm_model = selected
                self.logger.info(f"🔄 Switched to available model: {self.current_llm_model}")
            self.logger.info(f"✅ Ollama connection validated with {self.current_llm_model}")
        except Exception as e:
            self.logger.error(f"❌ Ollama validation failed: {e}")
            raise

    async def _optimize_cpu_affinity(self):
        """Set CPU affinity for optimal Pi 5 performance."""
        optimize_cpu_affinity(cores=(2, 3), logger=self.logger)

    def set_greeting_mode(self, mode: str = "mixed"):
        """Set the greeting mode for startup ('mixed', 'time_aware', 'glados', 'random')."""
        self.greeting_mode = mode
        self.logger.info(f"🎤 Greeting mode set to: {mode}")

    def _get_startup_greeting(self) -> str:
        mode = getattr(self, "greeting_mode", "mixed")
        return select_startup_greeting(
            mode,
            providers={
                "time_aware": get_time_aware_greeting,
                "glados": get_glados_greeting,
                "random": get_random_greeting,
                "mixed": get_mixed_greeting,
            },
        )

    def _get_pipeline_timeout(self, key: str, default: float) -> float:
        """Read a positive timeout value from ``config['pipeline']`` with safe fallback."""
        config = getattr(self, "config", None) or {}
        pipeline_cfg = config.get("pipeline", {}) if isinstance(config, dict) else {}
        value = pipeline_cfg.get(key, default)
        try:
            parsed = float(value)
            return parsed if parsed > 0 else default
        except (TypeError, ValueError):
            return default

    def _get_audio_device(self) -> str:
        """Return configured ALSA playback device from ``hardware.voice_bonnet.audio_device``."""
        config = getattr(self, "config", None) or {}
        return (
            config.get("hardware", {})
            .get("voice_bonnet", {})
            .get("audio_device", DEFAULT_ALSA_DEVICE)
        )

    def _get_recording_stop_event(self) -> threading.Event:
        """Return the active recording stop event, initializing lazily if needed."""
        event = getattr(self, "_recording_stop_event", None)
        if event is None:
            event = threading.Event()
            self._recording_stop_event = event
        return event

    def cancel_speaking(self) -> bool:
        """Cancel active TTS playback/streaming when the button is pressed (barge-in)."""
        speech_task = getattr(self, "_speech_task", None)
        if speech_task is not None and not speech_task.done():
            self._barge_in_task = speech_task
            speech_task.cancel()
            if getattr(self, "logger", None):
                self.logger.info("🛑 Button barge-in: cancelling active TTS playback")
            return True
        return False

    async def _run_speech_task(self, coro: Any) -> Any:
        """Run a speech/streaming coroutine as a cancellable task for button barge-in."""
        task = asyncio.create_task(coro)
        self._speech_task = task
        self._speech_interrupted = False
        self.is_speaking = True
        try:
            return await task
        except asyncio.CancelledError:
            if getattr(self, "_barge_in_task", None) is task:
                self._barge_in_task = None
                self._speech_interrupted = True
                if getattr(self, "logger", None):
                    self.logger.info("🛑 TTS playback interrupted by button barge-in")
                return None
            if not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
            raise
        finally:
            if getattr(self, "_speech_task", None) is task:
                self._speech_task = None
            self.is_speaking = False

    async def run(self):
        """Main event loop - wait for button presses and handle voice interactions."""
        await self.led_manager.show_success(1.0)
        self.logger.info("🎮 Voice AI Assistant ready! Press the button to speak...")
        await self.led_manager.show_idle()

        try:
            while True:
                self.button.update()

                if self.button.fell:
                    self.stats["button_presses"] += 1
                    if getattr(self, "is_speaking", False):
                        self.cancel_speaking()
                    elif not self.is_processing:
                        stop_event = self._get_recording_stop_event()
                        if stop_event.is_set():
                            self._recording_stop_event = threading.Event()
                        asyncio.create_task(self._handle_button_press())

                if self.button.rose and self.is_recording:
                    self._get_recording_stop_event().set()

                await asyncio.sleep(0.01)  # 100Hz polling
        except KeyboardInterrupt:
            self.logger.info("👋 Shutting down Voice AI Assistant...")
        finally:
            await self._cleanup()

    async def _handle_button_press(self):
        """Handle button press → record → transcribe → process → respond."""
        if self.is_processing:
            self.logger.info("⏳ Still processing previous request...")
            return

        self.is_processing = True
        start_time = time.time()
        total_timeout = self._get_pipeline_timeout("total_timeout", DEFAULT_TOTAL_TIMEOUT)

        try:
            await asyncio.wait_for(
                self._run_voice_interaction(start_time),
                timeout=total_timeout,
            )
        except asyncio.TimeoutError:
            self.stats["failed_queries"] += 1
            self.logger.error(f"⏱️ Voice interaction timed out after {total_timeout:.1f}s")
        except Exception as e:
            self.stats["failed_queries"] += 1
            self.logger.error(f"❌ Voice interaction failed: {e}")
        finally:
            self.is_processing = False
            self.is_recording = False
            self.is_speaking = False
            await self.led_manager.show_idle()

    async def _run_voice_interaction(self, start_time: float) -> None:
        self.logger.info("🎙️ Button pressed - Recording audio...")
        stop_event = self._get_recording_stop_event()
        if stop_event.is_set():
            self._recording_stop_event = threading.Event()
        self.is_recording = True
        try:
            await self.led_manager.show_listening()
            audio_file = await self._record_audio()
        finally:
            self.is_recording = False

        transcript = await self._process_stt(audio_file)
        if not transcript.text.strip():
            self.logger.warning("🔇 No speech detected")
            return

        self.logger.info(f"📝 Transcript: {transcript.text}")

        if await self._handle_voice_commands(transcript.text):
            return

        await self._stream_llm_and_speak(transcript.text)
        if getattr(self, "_speech_interrupted", False):
            return

        total_time = time.time() - start_time
        self.stats["successful_queries"] += 1
        self.logger.info(f"✅ Voice interaction completed in {total_time:.2f}s")

    def _record_audio_sync(self) -> str:
        """Blocking audio capture run on a worker thread so the asyncio loop stays responsive."""
        return record_audio_sync(
            audio=self.audio,
            audio_config=self.config["audio"],
            pipeline_config=self.config.get("pipeline", {}),
            stop_event=self._get_recording_stop_event(),
            logger=self.logger,
        )

    async def _record_audio(self) -> str:
        """Record audio from Voice Bonnet microphone without blocking the asyncio loop."""
        stop_event = self._get_recording_stop_event()
        self.is_recording = True
        completed_normally = False
        try:
            result = await asyncio.to_thread(self._record_audio_sync)
            completed_normally = True
            return result
        except Exception as e:
            self.logger.error(f"❌ Audio recording failed: {e}")
            raise
        finally:
            self.is_recording = False
            if completed_normally:
                stop_event.clear()
            else:
                stop_event.set()
                self._recording_stop_event = threading.Event()

    async def _process_stt(self, audio_file: str) -> STTResult:
        """Ultra-fast speech-to-text with INT8 quantized Parakeet-TDT."""
        stt_timeout = self._get_pipeline_timeout("stt_timeout", DEFAULT_STT_TIMEOUT)
        try:
            return await asyncio.wait_for(
                process_stt(
                    stt_model=self.stt_model,
                    audio_file=audio_file,
                    stats=self.stats,
                    logger=self.logger,
                ),
                timeout=stt_timeout,
            )
        except asyncio.TimeoutError:
            self.logger.error(f"⏱️ STT timed out after {stt_timeout:.1f}s")
            raise

    async def _handle_voice_commands(self, text: str) -> bool:
        """Handle special voice commands like 'swap model'."""
        command = match_voice_command(text)
        if command == "swap_model":
            await self._swap_llm_model()
            return True
        if command == "check_temperature":
            temp = self._get_cpu_temperature()
            await self._synthesize_and_play(format_temperature_response(temp))
            return True
        if command == "check_memory":
            import psutil

            memory = psutil.virtual_memory()
            await self._synthesize_and_play(
                format_memory_response(memory.percent, memory.available)
            )
            return True
        return False

    async def _swap_llm_model(self):
        """Switch between available LLM models."""
        try:
            models = await asyncio.to_thread(self.ollama_client.list)
            available_models = [m.model for m in models.models]
            cycled = next_model_in_cycle(self.current_llm_model, available_models)

            if cycled is None:
                response = "Only one model is available, cannot swap"
            else:
                self.current_llm_model, model_name = cycled
                response = f"Switched to {model_name} model"

            self.logger.info(f"🔄 {response}")
            await self._synthesize_and_play(response)
        except Exception as e:
            self.logger.error(f"❌ Model swap failed: {e}")
            await self._synthesize_and_play("Model swap failed")

    def _clean_llm_response(self, response_text: str) -> str:
        """Clean LLM response by removing template tags and artifacts."""
        return clean_llm_response(response_text)

    def _build_llm_options(self) -> tuple[str, Dict[str, Any]]:
        """Build system prompt and Ollama generation options from configuration."""
        return build_llm_options(self.config)

    async def _process_llm(self, text: str) -> str:
        """Generate LLM response using Ollama."""
        start_time = time.time()
        llm_timeout = self._get_pipeline_timeout("llm_timeout", DEFAULT_LLM_TIMEOUT)

        try:
            self.logger.info(f"🧠 Processing with {self.current_llm_model}...")
            await self.led_manager.show_thinking()

            system_prompt, options = self._build_llm_options()
            messages = build_chat_messages(system_prompt, text)

            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self.ollama_client.chat,
                    model=self.current_llm_model,
                    messages=messages,
                    options=options,
                ),
                timeout=llm_timeout,
            )

            processing_time = time.time() - start_time
            self.stats["avg_llm_time"] = update_running_average(
                self.stats["avg_llm_time"],
                self.stats["successful_queries"],
                processing_time,
            )

            response_text = self._clean_llm_response(extract_chunk_text(response))
            self.logger.info(f"🧠 LLM response ({processing_time:.2f}s): {response_text}...")
            return response_text
        except Exception as e:
            self.logger.error(f"❌ LLM processing failed: {e}")
            return FALLBACK_ERROR_RESPONSE

    async def _stream_llm_and_speak(self, text: str) -> str:
        """Stream Ollama tokens sentence-by-sentence into TTS to cut time-to-first-audio."""
        start_time = time.time()
        await self.led_manager.show_thinking()

        system_prompt, options = self._build_llm_options()
        messages = build_chat_messages(system_prompt, text)
        llm_timeout = self._get_pipeline_timeout("llm_timeout", DEFAULT_LLM_TIMEOUT)
        tts_timeout = self._get_pipeline_timeout("tts_timeout", DEFAULT_TTS_TIMEOUT)
        device = self._get_audio_device()

        if "_synthesize_and_play_with_waveform" in self.__dict__:
            coro = stream_llm_sentences(
                ollama_client=self.ollama_client,
                model=self.current_llm_model,
                prompt=text,
                options=options,
                on_sentence=self._synthesize_and_play_with_waveform,
                clean_fn=self._clean_llm_response,
                logger=self.logger,
                messages=messages,
                llm_timeout=llm_timeout,
            )
        else:
            coro = self._stream_llm_and_speak_decoupled(
                messages=messages,
                options=options,
                llm_timeout=llm_timeout,
                tts_timeout=tts_timeout,
                device=device,
            )

        full_text = await self._run_speech_task(coro)
        if getattr(self, "_speech_interrupted", False):
            return ""

        processing_time = time.time() - start_time
        self.stats["avg_llm_time"] = update_running_average(
            self.stats["avg_llm_time"],
            self.stats["successful_queries"],
            processing_time,
        )
        return full_text or ""

    async def _stream_llm_and_speak_decoupled(
        self,
        messages: list[Dict[str, str]],
        options: Dict[str, Any],
        llm_timeout: float,
        tts_timeout: float,
        device: str,
    ) -> str:
        """Decouple sentence synthesis from sequential ALSA playback across sentences."""
        sentence_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        playback_queue: asyncio.Queue[Optional[tuple[str, float]]] = asyncio.Queue(
            maxsize=2
        )
        query_tts_time = 0.0
        tts_sentence_count = 0

        async def enqueue_sentence(sentence: str) -> None:
            await sentence_queue.put(sentence)

        async def stream_task_fn() -> str:
            try:
                return await stream_llm_sentences(
                    ollama_client=self.ollama_client,
                    model=self.current_llm_model,
                    prompt="",
                    options=options,
                    on_sentence=enqueue_sentence,
                    clean_fn=self._clean_llm_response,
                    logger=self.logger,
                    messages=messages,
                    llm_timeout=llm_timeout,
                )
            finally:
                await sentence_queue.put(None)

        async def synthesizer_fn() -> None:
            try:
                while True:
                    sentence = await sentence_queue.get()
                    if sentence is None:
                        break
                    try:
                        wav_path, synth_elapsed = await asyncio.wait_for(
                            synthesize_to_wav(self.tts_manager, sentence),
                            timeout=tts_timeout,
                        )
                    except asyncio.TimeoutError:
                        raise
                    except Exception as exc:
                        self.logger.error(f"❌ TTS waveform synthesis failed: {exc}")
                        await self.led_manager.show_speaking()
                        await asyncio.sleep(2)
                        continue

                    try:
                        await playback_queue.put((wav_path, synth_elapsed))
                    except BaseException:
                        cleanup_temp_file(wav_path)
                        raise
            finally:
                await playback_queue.put(None)

        stream_task = asyncio.create_task(stream_task_fn())
        synthesizer_task = asyncio.create_task(synthesizer_fn())

        try:
            while True:
                item = await playback_queue.get()
                if item is None:
                    break
                wav_path, synth_elapsed = item
                try:
                    play_elapsed = await asyncio.wait_for(
                        play_wav_with_waveform(
                            wav_path,
                            led_manager=self.led_manager,
                            device=device,
                            cleanup=True,
                        ),
                        timeout=tts_timeout,
                    )
                    query_tts_time += synth_elapsed + play_elapsed
                    tts_sentence_count += 1
                except asyncio.TimeoutError:
                    cleanup_temp_file(wav_path)
                    raise
                except Exception as exc:
                    cleanup_temp_file(wav_path)
                    self.logger.error(f"❌ TTS waveform playback failed: {exc}")
                    await self.led_manager.show_speaking()
                    await asyncio.sleep(2)

            await synthesizer_task
            full_text = await stream_task

            if tts_sentence_count > 0:
                self.stats["avg_tts_time"] = update_running_average(
                    self.stats["avg_tts_time"],
                    self.stats["successful_queries"],
                    query_tts_time,
                )

            return full_text
        finally:
            for task in (stream_task, synthesizer_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(stream_task, synthesizer_task, return_exceptions=True)
            while not playback_queue.empty():
                leftover = playback_queue.get_nowait()
                if leftover is not None:
                    cleanup_temp_file(leftover[0])

    async def _synthesize_and_play(self, text: str):
        """Generate speech and play through Voice Bonnet using TTS Manager."""
        tts_timeout = self._get_pipeline_timeout("tts_timeout", DEFAULT_TTS_TIMEOUT)
        coro = asyncio.wait_for(
            synthesize_and_play(
                tts_manager=self.tts_manager,
                text=text,
                stats=self.stats,
                logger=self.logger,
                device=self._get_audio_device(),
                update_stats=not getattr(self, "_suppress_tts_stats", False),
            ),
            timeout=tts_timeout,
        )
        if getattr(self, "_speech_task", None) is None:
            await self._run_speech_task(coro)
        else:
            await coro

    async def _synthesize_and_play_with_waveform(self, text: str):
        """Generate speech and play with waveform LED visualization."""
        tts_timeout = self._get_pipeline_timeout("tts_timeout", DEFAULT_TTS_TIMEOUT)
        coro = asyncio.wait_for(
            synthesize_and_play_with_waveform(
                tts_manager=self.tts_manager,
                led_manager=self.led_manager,
                text=text,
                stats=self.stats,
                logger=self.logger,
                device=self._get_audio_device(),
                update_stats=not getattr(self, "_suppress_tts_stats", False),
            ),
            timeout=tts_timeout,
        )
        if getattr(self, "_speech_task", None) is None:
            await self._run_speech_task(coro)
        else:
            await coro

    def _get_cpu_temperature(self) -> float:
        """Get Raspberry Pi CPU temperature."""
        return get_cpu_temperature()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        return load_config(config_path)

    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration."""
        return setup_logging(
            self.config,
            logger_name=__name__,
            log_dir=PROJECT_ROOT / "logs",
        )

    async def speak_greeting(self, greeting_text):
        """Speak the startup greeting with waveform visualization."""
        self._suppress_tts_stats = True
        try:
            await self._synthesize_and_play_with_waveform(greeting_text)
            if not getattr(self, "_speech_interrupted", False):
                self.logger.info(f"🗣️ Startup greeting played: {greeting_text}")
        except Exception as e:
            self.logger.error(f"❌ Failed to play startup greeting: {e}")
        finally:
            self._suppress_tts_stats = False

    async def _cleanup(self):
        """Clean up resources."""
        self.logger.info("🧹 Cleaning up resources...")
        speech_task = getattr(self, "_speech_task", None)
        if speech_task is not None and not speech_task.done():
            speech_task.cancel()
            try:
                await speech_task
            except BaseException:
                pass
        self.led_manager.cleanup()

        if hasattr(self, "audio") and self.audio:
            self.audio.terminate()

        self.logger.info("📊 Final Statistics:")
        for key, value in self.stats.items():
            self.logger.info(f"  {key}: {value}")


def main():
    """Main entry point."""
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        print("⚠️ Warning: Not running as root. GPIO access may fail.")

    try:
        assistant = VoiceAIAssistant()

        async def run_assistant():
            if await assistant.initialize():
                await assistant.run()
            else:
                print("❌ Failed to initialize assistant")
                sys.exit(1)

        asyncio.run(run_assistant())
    except KeyboardInterrupt:
        print("\n👋 Voice AI Assistant stopped by user")
    except Exception as e:
        print(f"💥 Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
