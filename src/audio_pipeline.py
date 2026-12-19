"""Audio capture and speech-to-text (STT) helpers for Voice AI Assistant."""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pyaudio
import soundfile as sf

DEFAULT_SILENCE_THRESHOLD = 1000.0
DEFAULT_SILENCE_DURATION = 2.0
DEFAULT_SILENCE_CHUNKS = 20
DEFAULT_MIN_CHUNKS_BEFORE_SILENCE = 10


@dataclass
class AudioChunk:
    """Audio data chunk for processing."""

    data: np.ndarray
    sample_rate: int
    timestamp: float
    is_speech: bool = False


@dataclass
class STTResult:
    """Speech-to-text result."""

    text: str
    confidence: float
    processing_time: float


def update_running_average(
    current_avg: float,
    completed_count: int,
    new_value: float,
) -> float:
    """Update a running arithmetic mean given prior average and completed count."""
    if completed_count < 0:
        completed_count = 0
    return (current_avg * completed_count + new_value) / (completed_count + 1)


def compute_chunk_peak(raw_pcm: bytes) -> float:
    """Return peak absolute amplitude of a 16-bit PCM byte buffer."""
    if not raw_pcm:
        return 0.0
    samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.max(np.abs(samples)))


def is_silence_chunk(
    raw_pcm: bytes,
    threshold: float = DEFAULT_SILENCE_THRESHOLD,
) -> bool:
    """Return True when the peak amplitude of a 16-bit PCM chunk is below threshold."""
    return compute_chunk_peak(raw_pcm) < threshold


def compute_silence_chunk_limit(
    sample_rate: int,
    chunk_size: int,
    silence_duration: float = DEFAULT_SILENCE_DURATION,
) -> int:
    """Compute consecutive silent chunks matching ``sample_rate / chunk_size * silence_duration``."""
    if sample_rate <= 0 or chunk_size <= 0 or silence_duration <= 0:
        return DEFAULT_SILENCE_CHUNKS
    return max(1, int(round((sample_rate / chunk_size) * silence_duration)))


def resolve_vad_settings(
    config: Optional[Dict[str, Any]] = None,
    *,
    audio_config: Optional[Dict[str, Any]] = None,
    pipeline_config: Optional[Dict[str, Any]] = None,
) -> tuple[bool, float, int]:
    """Derive ``(vad_enabled, silence_threshold, silence_chunk_limit)`` from YAML config."""
    resolved_audio = audio_config
    resolved_pipeline = pipeline_config
    if config is not None:
        if "audio" in config or "pipeline" in config:
            if resolved_audio is None:
                resolved_audio = config.get("audio", {})
            if resolved_pipeline is None:
                resolved_pipeline = config.get("pipeline", {})
        elif resolved_audio is None:
            resolved_audio = config

    audio_cfg = resolved_audio or {}
    pipeline_cfg = resolved_pipeline or {}

    vad_enabled = bool(audio_cfg.get("vad_enabled", True))
    silence_threshold = float(
        audio_cfg.get("silence_threshold", DEFAULT_SILENCE_THRESHOLD)
    )
    sample_rate = int(audio_cfg.get("sample_rate", 16000))
    chunk_size = int(audio_cfg.get("chunk_size", 1024))
    silence_duration = float(
        pipeline_cfg.get(
            "silence_duration",
            audio_cfg.get("silence_duration", DEFAULT_SILENCE_DURATION),
        )
    )
    silence_chunk_limit = compute_silence_chunk_limit(
        sample_rate=sample_rate,
        chunk_size=chunk_size,
        silence_duration=silence_duration,
    )
    return vad_enabled, silence_threshold, silence_chunk_limit


def record_audio_sync(
    audio: Any,
    audio_config: Dict[str, Any],
    stop_event: Optional[threading.Event] = None,
    logger: Optional[logging.Logger] = None,
    silence_threshold: Optional[float] = None,
    silence_chunk_limit: Optional[int] = None,
    min_chunks_before_silence: int = DEFAULT_MIN_CHUNKS_BEFORE_SILENCE,
    pipeline_config: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    vad_enabled: Optional[bool] = None,
) -> str:
    """Blocking microphone capture meant to run on a worker thread.

    Stops when ``stop_event`` is set (button released), ``max_record_duration`` elapses,
    or sustained silence is detected after the initial warm-up frames.
    Never touches GPIO/Debouncer state from this worker thread.
    """
    effective_audio_cfg = (
        config.get("audio", audio_config) if config is not None else audio_config
    )
    effective_pipeline_cfg = (
        config.get("pipeline", pipeline_config)
        if config is not None
        else pipeline_config
    )

    sample_rate = effective_audio_cfg["sample_rate"]
    channels = effective_audio_cfg["channels"]
    chunk_size = effective_audio_cfg["chunk_size"]
    max_duration = effective_audio_cfg["max_record_duration"]

    cfg_vad_enabled, cfg_threshold, cfg_chunk_limit = resolve_vad_settings(
        audio_config=effective_audio_cfg,
        pipeline_config=effective_pipeline_cfg,
    )
    effective_vad = cfg_vad_enabled if vad_enabled is None else bool(vad_enabled)
    effective_threshold = (
        cfg_threshold if silence_threshold is None else float(silence_threshold)
    )
    effective_chunk_limit = (
        cfg_chunk_limit
        if silence_chunk_limit is None
        else int(silence_chunk_limit)
    )

    stream = audio.open(
        format=pyaudio.paInt16,
        channels=channels,
        rate=sample_rate,
        input=True,
        frames_per_buffer=chunk_size,
    )

    frames: list[bytes] = []
    silence_count = 0
    start_time = time.time()
    try:
        if logger:
            logger.info("🔴 Recording... (speak now)")
        while time.time() - start_time < max_duration:
            if stop_event is not None and stop_event.is_set():
                break

            data = stream.read(chunk_size, exception_on_overflow=False)
            frames.append(data)

            # Reset per-recording silence counter to avoid premature cutoffs
            if (
                effective_vad
                and len(frames) > min_chunks_before_silence
                and is_silence_chunk(data, threshold=effective_threshold)
            ):
                silence_count += 1
                if silence_count > effective_chunk_limit:
                    break
            else:
                silence_count = 0
    finally:
        stream.stop_stream()
        stream.close()

    audio_data = np.frombuffer(b"".join(frames), dtype=np.int16)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
        temp_path = temp_file.name
    try:
        sf.write(temp_path, audio_data, sample_rate)
    except BaseException:
        try:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        except OSError:
            pass
        raise

    duration = len(audio_data) / sample_rate
    if logger:
        logger.info(f"⏹️ Recording stopped ({duration:.1f}s)")
    return temp_path


async def process_stt(
    stt_model: Any,
    audio_file: str,
    stats: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
) -> STTResult:
    """Run speech-to-text on a temporary WAV file and always delete the temp file."""
    start_time = time.time()

    try:
        if logger:
            logger.info("🔥 Processing STT with INT8 Parakeet-TDT...")

        transcript = await asyncio.to_thread(stt_model.recognize, audio_file)
        processing_time = time.time() - start_time

        stats["avg_stt_time"] = update_running_average(
            stats["avg_stt_time"],
            stats["successful_queries"],
            processing_time,
        )

        if logger:
            logger.info(
                f"⚡ STT completed in {processing_time:.3f}s (avg: {stats['avg_stt_time']:.3f}s)"
            )

        return STTResult(
            text=transcript,
            confidence=1.0,  # onnx-asr doesn't provide confidence
            processing_time=processing_time,
        )
    except Exception as e:
        if logger:
            logger.error(f"❌ STT processing failed: {e}")
        raise
    finally:
        try:
            if os.path.exists(audio_file):
                os.unlink(audio_file)
        except OSError:
            pass
