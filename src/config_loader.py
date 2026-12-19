"""Configuration, logging, and Raspberry Pi system helpers for Voice AI Assistant."""
from __future__ import annotations

import copy
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_FILE = PROJECT_ROOT / "config" / "voice_ai_config.yaml"
DEFAULT_THERMAL_ZONE_PATH = "/sys/class/thermal/thermal_zone0/temp"

DEFAULT_CONFIG: Dict[str, Any] = {
    "audio": {
        "sample_rate": 16000,
        "channels": 1,
        "chunk_size": 1024,
        "max_record_duration": 10,
        "silence_threshold": 1000,
        "vad_enabled": True,
    },
    "hardware": {
        "voice_bonnet": {
            "button_pin": "D17",
            "audio_device": "plughw:0,0",
        }
    },
    "llm": {"default_model": "gemma2:2b-instruct-q4_0"},
    "pipeline": {
        "silence_duration": 2.0,
        "stt_timeout": 10,
        "llm_timeout": 10,
        "tts_timeout": 10,
        "total_timeout": 45,
    },
    "tts": {"device": "cpu", "voice": "default"},
    "logging": {"level": "INFO"},
}


def get_default_config() -> Dict[str, Any]:
    """Return a fresh deep copy of the minimal fallback configuration."""
    return copy.deepcopy(DEFAULT_CONFIG)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration, falling back to minimal defaults on error."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if not isinstance(config, dict):
            return get_default_config()
        return config
    except Exception as e:
        print(f"Error loading config: {e}")
        return get_default_config()


def setup_logging(
    config: Dict[str, Any],
    logger_name: str = "voice_ai_assistant",
    log_dir: Optional[Path] = None,
) -> logging.Logger:
    """Configure console + file logging and return the named logger."""
    resolved_log_dir = log_dir if log_dir is not None else PROJECT_ROOT / "logs"
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    level_name = str(config.get("logging", {}).get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(resolved_log_dir / "voice_ai.log"),
        ],
    )
    return logging.getLogger(logger_name)


def get_cpu_temperature(thermal_path: str = DEFAULT_THERMAL_ZONE_PATH) -> float:
    """Read Raspberry Pi CPU temperature in degrees Celsius, or 0.0 if unavailable."""
    try:
        with open(thermal_path, "r") as f:
            return float(f.read()) / 1000.0
    except Exception:
        return 0.0


def optimize_cpu_affinity(
    cores: Iterable[int] = (2, 3),
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Pin the current process to dedicated AI CPU cores when supported."""
    core_list = list(cores)
    try:
        import psutil

        process = psutil.Process()
        process.cpu_affinity(core_list)
        if logger:
            logger.info(
                f"⚡ CPU affinity set to cores {core_list[0]}-{core_list[-1]} for AI processing"
                if len(core_list) >= 2
                else f"⚡ CPU affinity set to cores {core_list} for AI processing"
            )
        return True
    except Exception as e:
        if logger:
            logger.warning(f"⚠️ Could not set CPU affinity: {e}")
        return False
