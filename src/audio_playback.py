"""TTS audio normalization, WAV persistence, and ALSA playback helpers."""
from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import time
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf

try:
    from .audio_pipeline import update_running_average
except ImportError:
    from audio_pipeline import update_running_average

DEFAULT_PLAYBACK_SAMPLE_RATE = 22050
DEFAULT_ALSA_DEVICE = "plughw:0,0"


def normalize_and_quantize_pcm16(audio_data: np.ndarray) -> np.ndarray:
    """Prevent clipping (>1.0) without boosting quiet audio, then convert to int16."""
    arr = np.asarray(audio_data, dtype=np.float32)
    if arr.size == 0:
        return np.empty(0, dtype=np.int16)
    max_val = float(np.max(np.abs(arr)))
    if max_val > 1.0:
        arr = arr / max_val
    return (arr * 32767).astype(np.int16)


def write_wav_temp_file(
    audio_int16: np.ndarray,
    sample_rate: int = DEFAULT_PLAYBACK_SAMPLE_RATE,
) -> str:
    """Write int16 audio to a temporary WAV file and return its path."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_path = temp_file.name
    try:
        sf.write(temp_path, audio_int16, samplerate=sample_rate)
    except BaseException:
        cleanup_temp_file(temp_path)
        raise
    return temp_path


def cleanup_temp_file(path: str) -> None:
    """Best-effort deletion of a temporary file."""
    try:
        os.unlink(path)
    except OSError:
        pass


async def play_wav_file(
    wav_path: str,
    device: str = DEFAULT_ALSA_DEVICE,
) -> int:
    """Play a WAV file through ALSA ``aplay`` and return its exit code."""
    process = await asyncio.create_subprocess_exec(
        "aplay",
        "-D",
        device,
        wav_path,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    return await process.wait()


async def synthesize_and_play(
    tts_manager: Any,
    text: str,
    stats: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
    sample_rate: int = DEFAULT_PLAYBACK_SAMPLE_RATE,
    device: str = DEFAULT_ALSA_DEVICE,
) -> None:
    """Generate speech via TTSManager and play it through ALSA."""
    start_time = time.time()
    temp_path: Optional[str] = None

    try:
        audio_data = await tts_manager.generate_speech(text)
        audio_int16 = normalize_and_quantize_pcm16(audio_data)
        temp_path = write_wav_temp_file(audio_int16, sample_rate=sample_rate)
        await play_wav_file(temp_path, device=device)

        processing_time = time.time() - start_time
        stats["avg_tts_time"] = update_running_average(
            stats["avg_tts_time"],
            stats["successful_queries"],
            processing_time,
        )

        engine_info = tts_manager.get_engine_info()
        if logger:
            logger.info(
                f"🔊 Audio played with {engine_info['engine']} ({processing_time:.2f}s)"
            )
    except Exception as e:
        if logger:
            logger.error(f"❌ TTS/Audio playback failed: {e}")
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)


async def synthesize_and_play_with_waveform(
    tts_manager: Any,
    led_manager: Any,
    text: str,
    stats: Dict[str, Any],
    logger: Optional[logging.Logger] = None,
    sample_rate: int = DEFAULT_PLAYBACK_SAMPLE_RATE,
    device: str = DEFAULT_ALSA_DEVICE,
) -> None:
    """Generate speech and play it with synchronized LED waveform visualization."""
    start_time = time.time()
    temp_audio_path: Optional[str] = None

    try:
        audio_data = await tts_manager.generate_speech(text)
        audio_int16 = normalize_and_quantize_pcm16(audio_data)
        temp_audio_path = write_wav_temp_file(audio_int16, sample_rate=sample_rate)

        await led_manager.show_speaking_with_waveform(temp_audio_path)
        await play_wav_file(temp_audio_path, device=device)

        processing_time = time.time() - start_time
        stats["avg_tts_time"] = update_running_average(
            stats["avg_tts_time"],
            stats["successful_queries"],
            processing_time,
        )

        if logger:
            logger.info(f"🔊 Audio played ({processing_time:.2f}s)")
    except Exception as e:
        if logger:
            logger.error(f"❌ TTS waveform synthesis failed: {e}")
        await led_manager.show_speaking()
        await asyncio.sleep(2)
    finally:
        if temp_audio_path:
            cleanup_temp_file(temp_audio_path)
