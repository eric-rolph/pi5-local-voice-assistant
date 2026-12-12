"""Voice command matching, response formatting, and startup greeting selection."""
from __future__ import annotations

from typing import Callable, Mapping, Optional, Tuple

try:
    from .greeting_phrases import (
        get_glados_greeting,
        get_mixed_greeting,
        get_random_greeting,
        get_time_aware_greeting,
    )
except ImportError:
    from greeting_phrases import (
        get_glados_greeting,
        get_mixed_greeting,
        get_random_greeting,
        get_time_aware_greeting,
    )

MODEL_SWAP_PHRASES: Tuple[str, ...] = (
    "swap model",
    "switch model",
    "change model",
)


def match_voice_command(text: str) -> Optional[str]:
    """Identify built-in voice commands from a transcript string.

    Returns ``"swap_model"``, ``"check_temperature"``, ``"check_memory"``, or ``None``.
    """
    text_lower = text.lower().strip()
    if any(phrase in text_lower for phrase in MODEL_SWAP_PHRASES):
        return "swap_model"
    if "check temperature" in text_lower:
        return "check_temperature"
    if "check memory" in text_lower:
        return "check_memory"
    return None


def format_temperature_response(temp_c: float) -> str:
    """Format CPU temperature as a spoken sentence."""
    return f"CPU temperature is {temp_c:.1f} degrees Celsius"


def format_memory_response(percent: float, available_bytes: int) -> str:
    """Format memory usage stats as a spoken sentence."""
    available_mb = available_bytes // (1024**2)
    return f"Memory usage is {percent:.1f} percent, {available_mb} megabytes available"


def select_startup_greeting(
    mode: str = "mixed",
    *,
    providers: Optional[Mapping[str, Callable[[], str]]] = None,
) -> str:
    """Select a startup greeting according to the configured greeting mode."""
    resolved: dict[str, Callable[[], str]] = {
        "time_aware": get_time_aware_greeting,
        "glados": get_glados_greeting,
        "random": get_random_greeting,
        "mixed": get_mixed_greeting,
    }
    if providers:
        resolved.update(providers)
    return resolved.get(mode, resolved["mixed"])()
