"""
Visual HUD module for JARVIS AI Voice Assistant.
"""

from jarvis.ui.envelope import compute_audio_envelope
from jarvis.ui.events import HUDEventBus, hud_event_bus
from jarvis.ui.server import HUDServer

__all__ = [
    "HUDEventBus",
    "hud_event_bus",
    "HUDServer",
    "compute_audio_envelope",
]
