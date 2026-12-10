"""Tests for src/led_manager_enhanced.py with mocked Raspberry Pi GPIO / APA102 DotStar."""
from __future__ import annotations

import asyncio
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

import led_manager_enhanced as led_mod
from led_manager_enhanced import AudioVisualizer, LEDManager


def _write_test_wav(path: Path, samples: np.ndarray, sample_rate: int = 8000, channels: int = 1) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # int16
        wf.setframerate(sample_rate)
        wf.writeframes(samples.astype(np.int16).tobytes())
    return path


def test_led_manager_initializes_dotstar_and_clears_leds(monkeypatch, fake_dotstar_cls):
    monkeypatch.setattr(led_mod, "GPIO_AVAILABLE", True)
    monkeypatch.setattr(led_mod.adafruit_dotstar, "DotStar", fake_dotstar_cls)

    mgr = LEDManager(brightness=0.25)
    assert mgr.is_available() is True
    assert isinstance(mgr.dots, fake_dotstar_cls)
    assert mgr.dots.n == 3
    assert mgr.dots.brightness == pytest.approx(0.25)
    assert mgr.dots[:] == [(0, 0, 0), (0, 0, 0), (0, 0, 0)]


def test_led_manager_handles_hardware_init_error(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("SPI bus busy")

    monkeypatch.setattr(led_mod, "GPIO_AVAILABLE", True)
    monkeypatch.setattr(led_mod.adafruit_dotstar, "DotStar", boom)

    mgr = LEDManager()
    assert mgr.is_available() is False
    # Subsequent calls must be safe no-ops
    mgr.set_color(0, (255, 0, 0))
    mgr.set_all((0, 255, 0))
    mgr.clear_all()
    mgr.cleanup()


def test_led_manager_simulation_mode_when_gpio_unavailable(monkeypatch):
    monkeypatch.setattr(led_mod, "GPIO_AVAILABLE", False)

    mgr = LEDManager()
    assert mgr.is_available() is False

    async def exercise():
        await mgr.show_idle()
        await mgr.show_listening()
        await mgr.show_thinking()
        await mgr.show_speaking()
        await mgr.show_audio_visualization(10)
        mgr.cleanup()

    asyncio.run(exercise())
    assert mgr.dots is None


def test_led_manager_color_helpers_and_static_states(monkeypatch, fake_dotstar_cls):
    monkeypatch.setattr(led_mod, "GPIO_AVAILABLE", True)
    monkeypatch.setattr(led_mod.adafruit_dotstar, "DotStar", fake_dotstar_cls)

    async def run_states():
        mgr = LEDManager()
        mgr.set_color(1, (10, 20, 30))
        assert mgr.dots[1] == (10, 20, 30)

        await mgr.show_listening()
        assert mgr.dots[:] == [(30, 120, 120)] * 3

        await mgr.show_speaking()
        assert mgr.dots[:] == [(255, 160, 60)] * 3

        await mgr.show_success(duration=0.005)
        assert mgr.dots[:] == [(0, 255, 0)] * 3

        mgr.cleanup()
        assert mgr.dots[:] == [(0, 0, 0)] * 3

    asyncio.run(run_states())


def test_led_manager_animated_state_transitions_cancel_previous_task(monkeypatch, fake_dotstar_cls):
    monkeypatch.setattr(led_mod, "GPIO_AVAILABLE", True)
    monkeypatch.setattr(led_mod.adafruit_dotstar, "DotStar", fake_dotstar_cls)

    async def run_transitions():
        mgr = LEDManager()

        await mgr.show_startup()
        startup_task = mgr.current_animation_task
        await asyncio.sleep(0.06)
        assert startup_task is not None and not startup_task.done()

        await mgr.show_loading("stt")
        loading_task = mgr.current_animation_task
        assert startup_task.cancelled() or startup_task.done()
        await asyncio.sleep(0.05)

        await mgr.show_idle()
        idle_task = mgr.current_animation_task
        assert loading_task.cancelled() or loading_task.done()
        await asyncio.sleep(0.06)

        await mgr.show_thinking()
        thinking_task = mgr.current_animation_task
        assert idle_task.cancelled() or idle_task.done()
        await asyncio.sleep(0.12)
        # Thinking spinner drives blue channel only across the 3 LEDs
        assert any(r == 0 and g == 0 and b > 0 for (r, g, b) in mgr.dots[:])

        # Transitioning to steady listening cancels thinking spinner
        await mgr.show_listening()
        assert thinking_task.cancelled() or thinking_task.done()
        assert mgr.thinking_stop_event.is_set()
        assert mgr.dots[:] == [(30, 120, 120)] * 3

        mgr.cleanup()

    asyncio.run(run_transitions())


def test_led_manager_waveform_from_wav_and_dynamic_fallback(monkeypatch, tmp_path: Path, fake_dotstar_cls):
    monkeypatch.setattr(led_mod, "GPIO_AVAILABLE", True)
    monkeypatch.setattr(led_mod.adafruit_dotstar, "DotStar", fake_dotstar_cls)

    # 150ms 440Hz sine wave (3 chunks at 50ms each)
    sr = 8000
    t = np.linspace(0, 0.15, int(sr * 0.15), endpoint=False)
    samples = (12000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    wav_path = _write_test_wav(tmp_path / "speech.wav", samples, sample_rate=sr, channels=1)

    async def run_waveform():
        mgr = LEDManager()
        await mgr.show_speaking_with_waveform(str(wav_path))
        assert mgr.current_animation_task is not None
        await mgr.current_animation_task
        # Verify warm RGB values were written during waveform playback
        assert len(mgr.dots.history) >= 3
        last_frame = mgr.dots.history[-1]
        for r, g, b in last_frame:
            assert 20 <= r <= 255
            assert 15 <= g <= 255
            assert 10 <= b <= 255
            assert r >= g >= b

        # None audio path triggers dynamic speaking animation
        await mgr.show_speaking_with_waveform(None)
        await asyncio.sleep(0.05)
        assert mgr.current_animation_task is not None and not mgr.current_animation_task.done()
        await mgr._stop_current_animation()
        mgr.cleanup()

    asyncio.run(run_waveform())


def test_led_manager_display_audio_level_vu_meter(monkeypatch, fake_dotstar_cls):
    monkeypatch.setattr(led_mod, "GPIO_AVAILABLE", True)
    monkeypatch.setattr(led_mod.adafruit_dotstar, "DotStar", fake_dotstar_cls)

    mgr = LEDManager()

    # Silent -> all off
    mgr._display_audio_level(0.0)
    assert mgr.dots[:] == [(0, 0, 0)] * 3

    # Low level (<0.3) -> green on LED 0
    mgr._display_audio_level(0.25)
    assert mgr.dots[0][0] == 0 and mgr.dots[0][1] > 0 and mgr.dots[0][2] == 0
    assert mgr.dots[1] == (0, 0, 0)

    # Mid level (0.5) -> yellow on LEDs 0 & 1 with fade
    mgr._display_audio_level(0.5)
    assert mgr.dots[0][0] > 0 and mgr.dots[0][1] > 0 and mgr.dots[0][2] == 0
    assert mgr.dots[1][1] < mgr.dots[0][1]
    assert mgr.dots[2] == (0, 0, 0)

    # High level (0.9) -> red across all 3 LEDs with fade
    mgr._display_audio_level(0.9)
    assert mgr.dots[0][0] == 255
    assert mgr.dots[0][0] > mgr.dots[1][0] > mgr.dots[2][0] > 0


def test_audio_visualizer_rms_smoothing_and_error_handling(monkeypatch):
    loud_chunk = np.full((480, 1), 16384, dtype=np.int16)

    fake_stream = MagicMock()
    fake_stream.__enter__.return_value = fake_stream
    fake_stream.read.return_value = (loud_chunk, False)

    monkeypatch.setattr(led_mod.sd, "InputStream", MagicMock(return_value=fake_stream))

    with AudioVisualizer(samplerate=16000, block_ms=30) as viz:
        lvl1 = viz.get_audio_level()
        lvl2 = viz.get_audio_level()
        assert 0.0 < lvl1 < lvl2 <= 1.0
    fake_stream.__exit__.assert_called_once()

    # Stream open failure falls back cleanly to level 0.0
    monkeypatch.setattr(led_mod.sd, "InputStream", MagicMock(side_effect=OSError("no mic")))
    with AudioVisualizer() as viz_fail:
        assert viz_fail.stream is None
        assert viz_fail.get_audio_level() == 0.0
