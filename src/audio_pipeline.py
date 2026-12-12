"""Audio capture and speech-to-text (STT) helpers for Voice AI Assistant."""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pyaudio
import soundfile as sf

DEFAULT_SILENCE_THRESHOLD = 1000.0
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


def record_audio_sync(
    audio: Any,
    button: Any,
    audio_config: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
    silence_threshold: float = DEFAULT_SILENCE_THRESHOLD,
    silence_chunk_limit: int = DEFAULT_SILENCE_CHUNKS,
    min_chunks_before_silence: int = DEFAULT_MIN_CHUNKS_BEFORE_SILENCE,
) -> str:
    """Blocking microphone capture meant to run on a worker thread.

    Stops when the button is released, max_record_duration elapses, or sustained
    silence is detected after the initial warm-up frames.
    """
    sample_rate = audio_config["sample_rate"]
    channels = audio_config["channels"]
    chunk_size = audio_config["chunk_size"]
    max_duration = audio_config["max_record_duration"]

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
            button.update()
            if button.rose:  # Button released
                break

            data = stream.read(chunk_size, exception_on_overflow=False)
            frames.append(data)

            # Reset per-recording silence counter to avoid premature cutoffs
            if len(frames) > min_chunks_before_silence and is_silence_chunk(
                data, threshold=silence_threshold
            ):
                silence_count += 1
                if silence_count > silence_chunk_limit:  # ~2 seconds of silence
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
