"""Hardware-independent test configuration and module stubs for pi5-local-voice-assistant.

Installs lightweight stubs for Raspberry Pi GPIO, DotStar LEDs, audio I/O,
onnx-asr, and ollama BEFORE importing modules from `src/` so the entire test
suite runs cleanly on Windows and Linux CI without Pi hardware or heavy ML wheels.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class FakeDotStar:
    """In-memory stand-in for adafruit_dotstar.DotStar (APA102 RGB LED strip)."""

    def __init__(self, clock, data, n: int, brightness: float = 1.0, auto_write: bool = True):
        self.clock = clock
        self.data = data
        self.n = n
        self.brightness = brightness
        self.auto_write = auto_write
        self._pixels = [(0, 0, 0)] * n
        self.history: list[list[tuple[int, int, int]]] = []

    def __getitem__(self, idx):
        return self._pixels[idx]

    def __setitem__(self, idx, value):
        if isinstance(idx, slice):
            self._pixels[idx] = list(value)
        else:
            self._pixels[idx] = value
        self.history.append(list(self._pixels))

    def __len__(self) -> int:
        return len(self._pixels)


def _install_hardware_stubs() -> None:
    """Register stub modules for hardware/audio/ML libraries not present in CI."""
    if "board" not in sys.modules:
        board_mod = types.ModuleType("board")
        board_mod.D5 = "PIN_D5"
        board_mod.D6 = "PIN_D6"
        board_mod.D17 = "PIN_D17"
        sys.modules["board"] = board_mod

    if "adafruit_dotstar" not in sys.modules:
        dotstar_mod = types.ModuleType("adafruit_dotstar")
        dotstar_mod.DotStar = FakeDotStar
        sys.modules["adafruit_dotstar"] = dotstar_mod

    if "digitalio" not in sys.modules:
        digitalio_mod = types.ModuleType("digitalio")

        class Direction:
            INPUT = "INPUT"
            OUTPUT = "OUTPUT"

        class Pull:
            UP = "UP"
            DOWN = "DOWN"

        class DigitalInOut:
            def __init__(self, pin):
                self.pin = pin
                self.direction = None
                self.pull = None
                self.value = True

        digitalio_mod.Direction = Direction
        digitalio_mod.Pull = Pull
        digitalio_mod.DigitalInOut = DigitalInOut
        sys.modules["digitalio"] = digitalio_mod

    if "adafruit_debouncer" not in sys.modules:
        debouncer_mod = types.ModuleType("adafruit_debouncer")

        class Debouncer:
            def __init__(self, pin):
                self.pin = pin
                self.fell = False
                self.rose = False
                self.value = True

            def update(self):
                pass

        debouncer_mod.Debouncer = Debouncer
        sys.modules["adafruit_debouncer"] = debouncer_mod

    if "pyaudio" not in sys.modules:
        pyaudio_mod = types.ModuleType("pyaudio")
        pyaudio_mod.paInt16 = 8
        pyaudio_mod.PyAudio = MagicMock
        sys.modules["pyaudio"] = pyaudio_mod

    if "sounddevice" not in sys.modules:
        sd_mod = types.ModuleType("sounddevice")
        sd_mod.InputStream = MagicMock
        sys.modules["sounddevice"] = sd_mod

    if "soundfile" not in sys.modules:
        sf_mod = types.ModuleType("soundfile")
        sf_mod.read = MagicMock()
        sf_mod.write = MagicMock()
        sys.modules["soundfile"] = sf_mod

    if "onnx_asr" not in sys.modules:
        onnx_asr_mod = types.ModuleType("onnx_asr")
        onnx_asr_mod.load_model = MagicMock()
        sys.modules["onnx_asr"] = onnx_asr_mod

    if "ollama" not in sys.modules:
        ollama_mod = types.ModuleType("ollama")
        ollama_mod.Client = MagicMock
        sys.modules["ollama"] = ollama_mod


_install_hardware_stubs()


@pytest.fixture
def config_path() -> Path:
    return ROOT / "config" / "voice_ai_config.yaml"


@pytest.fixture
def fake_dotstar_cls():
    return FakeDotStar
