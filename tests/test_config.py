"""Tests for config/voice_ai_config.yaml schema validation and config loading."""
from __future__ import annotations

from pathlib import Path

import yaml

from tts_manager import TTSManager
from voice_ai_assistant import VoiceAIAssistant


REQUIRED_TOP_LEVEL_KEYS = {
    "audio",
    "hardware",
    "llm",
    "logging",
    "monitoring",
    "pipeline",
    "service",
    "stt",
    "tts",
    "tts_engine",
}


def test_voice_ai_config_yaml_loads_and_has_required_sections(config_path: Path):
    assert config_path.exists()
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert isinstance(cfg, dict)
    assert REQUIRED_TOP_LEVEL_KEYS.issubset(cfg.keys())


def test_audio_and_hardware_config_values_are_valid(config_path: Path):
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    audio = cfg["audio"]
    assert audio["sample_rate"] in (16000, 22050, 44100, 48000)
    assert audio["channels"] in (1, 2)
    assert audio["chunk_size"] > 0
    assert audio["max_record_duration"] > 0
    assert audio["silence_threshold"] > 0

    hw = cfg["hardware"]
    assert hw["voice_bonnet"]["button_pin"].startswith("D")
    assert hw["voice_bonnet"]["audio_device"]
    assert hw["raspberry_pi"]["cpu_cores"] >= 1
    assert hw["raspberry_pi"]["memory_limit_mb"] > 0


def test_llm_pipeline_stt_and_tts_config_consistency(config_path: Path):
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    llm = cfg["llm"]
    assert llm["default_model"]
    assert 0.0 <= llm["temperature"] <= 2.0
    assert 0.0 < llm["top_p"] <= 1.0
    assert llm["max_tokens"] > 0
    assert llm["context_settings"]["num_ctx"] >= 256
    assert llm["context_settings"]["num_batch"] >= 1

    pipeline = cfg["pipeline"]
    cores = cfg["hardware"]["raspberry_pi"]["cpu_cores"]
    assert all(0 <= c < cores for c in pipeline["cpu_affinity"])
    assert pipeline["stt_timeout"] > 0
    assert pipeline["llm_timeout"] > 0
    assert pipeline["tts_timeout"] > 0
    assert pipeline["total_timeout"] >= (
        pipeline["stt_timeout"] + pipeline["llm_timeout"] + pipeline["tts_timeout"]
    )
    assert len(pipeline["model_swap_phrases"]) >= 1

    assert cfg["stt"]["model_name"]
    assert cfg["stt"]["quantization"] in ("int8", "fp16", "fp32")

    assert cfg["tts_engine"] in ("piper", "kittentts")
    tts_mgr = TTSManager(engine=cfg["tts_engine"], voice=cfg["tts"]["voice"])
    assert cfg["tts"]["voice"] in tts_mgr.available_voices


def test_load_config_returns_defaults_for_missing_file(tmp_path: Path):
    assistant = object.__new__(VoiceAIAssistant)
    cfg = assistant._load_config(str(tmp_path / "does_not_exist.yaml"))

    assert cfg["audio"]["sample_rate"] == 16000
    assert cfg["hardware"]["voice_bonnet"]["button_pin"] == "D17"
    assert "default_model" in cfg["llm"]
    assert cfg["logging"]["level"] == "INFO"


def test_load_config_returns_defaults_for_corrupt_yaml(tmp_path: Path):
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("audio: [unclosed", encoding="utf-8")

    assistant = object.__new__(VoiceAIAssistant)
    cfg = assistant._load_config(str(bad_file))
    assert cfg["audio"]["channels"] == 1
    assert cfg["hardware"]["voice_bonnet"]["button_pin"] == "D17"


def test_installer_downloads_the_default_voice():
    """A fresh install must fetch the voice that the shipped config selects."""
    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load(
        (root / "config" / "voice_ai_config.yaml").read_text(encoding="utf-8")
    )
    voice = TTSManager(engine="piper", voice=cfg["tts"]["voice"])
    downloads = [
        line
        for line in (root / "install.sh").read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("for file in ")
    ]

    assert len(downloads) == 1
    names = downloads[0].strip().removeprefix("for file in ").removesuffix("; do").split()
    assert names == [voice.piper_model_path.name, voice.piper_config_path.name]
