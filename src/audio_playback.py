"""TTS audio normalization, WAV persistence, and ALSA playback helpers."""
from __future__ import annotations

import asyncio
import inspect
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


def unpack_tts_output(
    result: Any,
    tts_manager: Any = None,
    default_sample_rate: int = DEFAULT_PLAYBACK_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Extract ``(samples, sample_rate)`` from ``TTSManager.generate_speech`` output."""
    if isinstance(result, tuple) and len(result) == 2:
        audio_data, sample_rate = result
        return audio_data, int(sample_rate)
    last_sr = getattr(tts_manager, "last_sample_rate", None)
    if (
        isinstance(last_sr, (int, float))
        and not isinstance(last_sr, bool)
        and last_sr > 0
    ):
        return result, int(last_sr)
    return result, int(default_sample_rate)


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


async def _stop_led_waveform_task(led_manager: Any) -> None:
    """Cancel and await any active LED waveform animation task cleanly."""
    if led_manager is None:
        return
    anim_task = getattr(led_manager, "current_animation_task", None)
    stop_fn = getattr(led_manager, "stop_animation", None) or getattr(
        led_manager, "_stop_current_animation", None
    )
    if inspect.iscoroutinefunction(stop_fn):
        try:
            await stop_fn()
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        return

    if asyncio.isfuture(anim_task):
        if not anim_task.done():
            anim_task.cancel()
        try:
            await anim_task
        except asyncio.CancelledError:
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
    try:
        return await process.wait()
    except BaseException:
        if getattr(process, "returncode", None) is None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=0.5)
            except BaseException:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
        raise


async def synthesize_to_wav(
    tts_manager: Any,
    text: str,
    sample_rate: Optional[int] = None,
) -> tuple[str, float]:
    """Synthesize speech to a normalized PCM16 temporary WAV file.

    Returns ``(wav_path, synth_elapsed_seconds)``.
    """
    start_time = time.time()
    default_sr = (
        DEFAULT_PLAYBACK_SAMPLE_RATE if sample_rate is None else int(sample_rate)
    )
    raw_result = await tts_manager.generate_speech(text)
    audio_data, resolved_sr = unpack_tts_output(
        raw_result,
        tts_manager=tts_manager,
        default_sample_rate=default_sr,
    )
    effective_sr = resolved_sr if sample_rate is None else int(sample_rate)
    audio_int16 = normalize_and_quantize_pcm16(audio_data)
    temp_path = write_wav_temp_file(audio_int16, sample_rate=effective_sr)
    return temp_path, time.time() - start_time


async def play_wav_with_waveform(
    wav_path: str,
    led_manager: Any,
    device: str = DEFAULT_ALSA_DEVICE,
    cleanup: bool = True,
) -> float:
    """Play a WAV file with LED waveform visualization and safe cleanup."""
    start_time = time.time()
    try:
        await led_manager.show_speaking_with_waveform(wav_path)
        await play_wav_file(wav_path, device=device)
        return time.time() - start_time
    finally:
        try:
            await _stop_led_waveform_task(led_manager)
        finally:
            if cleanup and wav_path:
                cleanup_temp_file(wav_path)


async def synthesize_and_play(
    tts_manager: Any,
    text: str,
    stats: Optional[Dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
    sample_rate: Optional[int] = None,
    device: str = DEFAULT_ALSA_DEVICE,
    update_stats: bool = True,
) -> float:
    """Generate speech via TTSManager and play it through ALSA."""
    start_time = time.time()
    temp_path: Optional[str] = None

    try:
        temp_path, _ = await synthesize_to_wav(
            tts_manager=tts_manager,
            text=text,
            sample_rate=sample_rate,
        )
        await play_wav_file(temp_path, device=device)

        processing_time = time.time() - start_time
        if update_stats and stats is not None:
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
        return processing_time
    except Exception as e:
        if logger:
            logger.error(f"❌ TTS/Audio playback failed: {e}")
        return 0.0
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)


async def synthesize_and_play_with_waveform(
    tts_manager: Any,
    led_manager: Any,
    text: str,
    stats: Optional[Dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
    sample_rate: Optional[int] = None,
    device: str = DEFAULT_ALSA_DEVICE,
    update_stats: bool = True,
) -> float:
    """Generate speech and play it with synchronized LED waveform visualization."""
    start_time = time.time()
    temp_audio_path: Optional[str] = None

    try:
        temp_audio_path, _ = await synthesize_to_wav(
            tts_manager=tts_manager,
            text=text,
            sample_rate=sample_rate,
        )

        await led_manager.show_speaking_with_waveform(temp_audio_path)
        await play_wav_file(temp_audio_path, device=device)

        processing_time = time.time() - start_time
        if update_stats and stats is not None:
            stats["avg_tts_time"] = update_running_average(
                stats["avg_tts_time"],
                stats["successful_queries"],
                processing_time,
            )

        if logger:
            logger.info(f"🔊 Audio played ({processing_time:.2f}s)")
        return processing_time
    except Exception as e:
        if logger:
            logger.error(f"❌ TTS waveform synthesis failed: {e}")
        await led_manager.show_speaking()
        await asyncio.sleep(2)
        return 0.0
    finally:
        try:
            await _stop_led_waveform_task(led_manager)
        finally:
            if temp_audio_path:
                cleanup_temp_file(temp_audio_path)
