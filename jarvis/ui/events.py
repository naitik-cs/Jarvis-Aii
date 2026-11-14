"""
Thread-safe event bus for real-time visual HUD communication.
Coordinates state transitions, transcriptions, responses, and audio levels
between the core orchestrator and the WebSocket broadcast server.
"""

from collections.abc import Callable
import queue
import threading
import time
from typing import Any

from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.ui.events")


class HUDEventBus:
    """
    Lightweight, thread-safe event bus.
    Ensures that real-time audio and inference paths NEVER block for UI events:
    level events are dropped when the queue is congested or rate-limited.
    """

    def __init__(self, maxsize: int = 200, min_level_interval_s: float = 0.05) -> None:
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=maxsize)
        self._listeners: list[Callable[[dict[str, Any]], None]] = []
        self._lock = threading.Lock()
        self._last_mic_level_time = 0.0
        self._min_level_interval_s = min_level_interval_s  # 20 per second max (50ms)

    def add_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Subscribes an event callback function."""
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Unsubscribes an event callback function."""
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def publish(self, event: dict[str, Any]) -> None:
        """
        Publishes a high-priority event (state, user_text, assistant_text, speech_envelope, info).
        Dispatches to registered callbacks and queues for WebSocket delivery.
        """
        # 1. Dispatch to synchronous listeners
        with self._lock:
            listeners = list(self._listeners)

        for listener in listeners:
            try:
                listener(event)
            except Exception as e:
                logger.debug(f"Error in HUD event listener: {e}")

        # 2. Put into broadcast queue
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            # If queue full, drop oldest item to make space for critical event
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(event)
            except (queue.Empty, queue.Full):
                pass

    def publish_level(self, event: dict[str, Any]) -> bool:
        """
        Publishes a high-frequency loudness level event (mic_level or speech_level).
        Rate-limited to at most 20/sec. Dropped immediately if queue is full or busy.
        Never blocks the audio capture thread.
        """
        now = time.perf_counter()
        if (now - self._last_mic_level_time) < self._min_level_interval_s:
            return False  # Rate limit exceeded; drop

        self._last_mic_level_time = now

        # If queue is more than 30% full, drop level events to prevent lagging the UI
        if self._queue.qsize() > 50:
            return False

        try:
            self._queue.put_nowait(event)
            # Dispatch to listeners
            with self._lock:
                listeners = list(self._listeners)
            for listener in listeners:
                try:
                    listener(event)
                except Exception:
                    pass
            return True
        except queue.Full:
            return False

    def get_event(self, timeout: float = 0.1) -> dict[str, Any] | None:
        """Retrieves the next queued event or None on timeout."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None


# Global singleton instance
hud_event_bus = HUDEventBus()
