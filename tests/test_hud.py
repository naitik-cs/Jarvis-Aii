"""
Unit and integration tests for Phase 5: JARVIS Visual HUD Interface.
Verifies thread-safe event bus, non-blocking rate-limited level dropping,
strict loopback 127.0.0.1 binding, 404 response on missing routes, WebSocket
schema compliance, audio envelope computation, and orchestrator parity with UI disabled.
"""

import asyncio
from pathlib import Path
import socket
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch
import wave

import aiohttp
import numpy as np

from jarvis.orchestrator import AssistantOrchestrator, AssistantState
from jarvis.ui.envelope import compute_audio_envelope
from jarvis.ui.events import HUDEventBus
from jarvis.ui.server import HUDServer, find_available_port


class TestHUDEventBus(unittest.TestCase):
    """Tests the thread-safe HUDEventBus queuing and dropping semantics."""

    def test_listener_pub_sub(self):
        """Validates that subscribed listeners receive published events."""
        bus = HUDEventBus()
        received = []

        def listener(evt):
            received.append(evt)

        bus.add_listener(listener)
        bus.publish({"type": "state", "state": "LISTENING"})
        bus.publish({"type": "user_text", "text": "hello jarvis"})

        self.assertEqual(len(received), 2)
        self.assertEqual(received[0], {"type": "state", "state": "LISTENING"})
        self.assertEqual(received[1], {"type": "user_text", "text": "hello jarvis"})

        bus.remove_listener(listener)
        bus.publish({"type": "state", "state": "IDLE"})
        self.assertEqual(len(received), 2)

    def test_event_ordering_in_queue(self):
        """Validates FIFO ordering for high-priority queued events."""
        bus = HUDEventBus()
        for i in range(5):
            bus.publish({"type": "state", "state": f"STATE_{i}"})

        for i in range(5):
            evt = bus.get_event(timeout=0.1)
            self.assertIsNotNone(evt)
            self.assertEqual(evt["state"], f"STATE_{i}")

        self.assertIsNone(bus.get_event(timeout=0.01))

    def test_level_rate_limiting(self):
        """Validates that publish_level enforces a maximum rate of 20 events/sec (50ms interval)."""
        bus = HUDEventBus(min_level_interval_s=0.05)

        # First call succeeds
        self.assertTrue(bus.publish_level({"type": "mic_level", "level": 0.5}))

        # Rapid subsequent calls within 50ms must be dropped
        for _ in range(5):
            self.assertFalse(bus.publish_level({"type": "mic_level", "level": 0.6}))

        # After sleeping > 50ms, the next call succeeds
        time.sleep(0.06)
        self.assertTrue(bus.publish_level({"type": "mic_level", "level": 0.7}))

    def test_level_dropping_under_queue_congestion(self):
        """
        Validates that mic_level events are immediately dropped when the queue
        is congested (> 50 items) so that the audio capture thread never blocks.
        """
        bus = HUDEventBus(maxsize=100)

        # Fill queue with 60 high-priority events
        for i in range(60):
            bus.publish({"type": "event", "idx": i})

        # Level event must be dropped due to queue congestion
        accepted = bus.publish_level({"type": "mic_level", "level": 0.8})
        self.assertFalse(accepted)

    def test_high_priority_events_never_blocked_by_full_queue(self):
        """Validates that publish drops oldest item if full rather than blocking."""
        bus = HUDEventBus(maxsize=3)
        bus.publish({"type": "msg", "idx": 1})
        bus.publish({"type": "msg", "idx": 2})
        bus.publish({"type": "msg", "idx": 3})

        # Queue is full, publishing idx 4 drops idx 1
        bus.publish({"type": "msg", "idx": 4})

        first = bus.get_event(timeout=0.05)
        self.assertEqual(first["idx"], 2)
        second = bus.get_event(timeout=0.05)
        self.assertEqual(second["idx"], 3)
        third = bus.get_event(timeout=0.05)
        self.assertEqual(third["idx"], 4)


class TestAudioEnvelope(unittest.TestCase):
    """Tests RMS audio envelope calculation for WAV and container formats."""

    def test_compute_wav_envelope(self):
        """Tests that a synthesized 16-bit PCM WAV produces scaled [0, 1] envelope values."""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = Path(f.name)

        try:
            # Generate a 200ms 440Hz sine wave (16kHz mono)
            sample_rate = 16000
            duration_s = 0.2
            t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
            sine_wave = (np.sin(2 * np.pi * 440 * t) * 16384).astype(np.int16)

            with wave.open(str(temp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(sine_wave.tobytes())

            envelope = compute_audio_envelope(temp_path, interval_ms=50)
            self.assertEqual(len(envelope), 4)  # 200ms / 50ms = 4 chunks
            for val in envelope:
                self.assertGreaterEqual(val, 0.0)
                self.assertLessEqual(val, 1.0)
                self.assertGreater(val, 0.1)  # Audible tone
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def test_compute_envelope_nonexistent_or_empty(self):
        """Tests that invalid or missing files return an empty list without raising exceptions."""
        self.assertEqual(compute_audio_envelope("nonexistent_audio_file.wav"), [])

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            empty_path = Path(f.name)

        try:
            self.assertEqual(compute_audio_envelope(empty_path), [])
        finally:
            if empty_path.exists():
                empty_path.unlink()


class TestHUDServer(unittest.TestCase):
    """Tests the aiohttp loopback server, port binding, and WebSocket streaming."""

    def test_loopback_only_and_port_fallback(self):
        """Validates that HUDServer binds to 127.0.0.1 and handles occupied ports."""
        bus = HUDEventBus()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        occupied_port = s.getsockname()[1]
        s.listen(1)

        server = HUDServer(event_bus=bus, port=occupied_port)
        self.assertEqual(server.host, "127.0.0.1")

        server.start()
        try:
            self.assertNotEqual(server.actual_port, occupied_port)
            self.assertGreater(server.actual_port, 0)
            self.assertIn("127.0.0.1", server.url)
        finally:
            server.stop()
            s.close()

    def test_server_routes_and_websocket_protocol(self):
        """
        Validates:
        - GET / serves ui/index.html with 200 OK.
        - GET /missing returns 404 Not Found.
        - WS /ws delivers initial state + info, and broadcasts event bus events.
        - Server ignores arbitrary client messages without crashing.
        """
        async def _run():
            bus = HUDEventBus()
            server = HUDServer(event_bus=bus, port=find_available_port(), mode="hybrid")
            server.start()

            try:
                async with aiohttp.ClientSession() as session:
                    # 1. Test GET /
                    async with session.get(f"{server.url}/") as resp:
                        self.assertEqual(resp.status, 200)
                        text = await resp.text()
                        self.assertTrue("<title>Voice interface</title>" in text or "Voice interface" in text)

                    # 2. Test GET /missing -> 404
                    async with session.get(f"{server.url}/not_found_endpoint") as resp_404:
                        self.assertEqual(resp_404.status, 404)

                    # 3. Test WS /ws
                    async with session.ws_connect(f"{server.url}/ws") as ws:
                        # Handshake message 1: initial state
                        msg1 = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg1.get("type"), "state")
                        self.assertEqual(msg1.get("state"), "IDLE")

                        # Handshake message 2: info with mode
                        msg2 = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg2.get("type"), "info")
                        self.assertEqual(msg2.get("mode"), "hybrid")

                        # 4. Client sends a dummy message (server must ignore it cleanly)
                        await ws.send_str('{"action":"do_something_unexpected"}')

                        # 5. Broadcast state transition
                        bus.publish({"type": "state", "state": "LISTENING"})
                        msg_state = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg_state, {"type": "state", "state": "LISTENING"})

                        # 6. Broadcast user_text
                        bus.publish({"type": "user_text", "text": "What time is it?"})
                        msg_user = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg_user, {"type": "user_text", "text": "What time is it?"})

                        # 7. Broadcast assistant_text
                        bus.publish({"type": "assistant_text", "text": "It is 8:30 PM."})
                        msg_reply = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg_reply, {"type": "assistant_text", "text": "It is 8:30 PM."})

                        # 8. Broadcast speech_envelope
                        bus.publish({"type": "speech_envelope", "values": [0.1, 0.5, 0.8], "interval_ms": 50})
                        msg_env = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg_env, {"type": "speech_envelope", "values": [0.1, 0.5, 0.8], "interval_ms": 50})

                        # 9. Broadcast mic_level
                        bus.publish({"type": "mic_level", "level": 0.42})
                        msg_mic = await ws.receive_json(timeout=2.0)
                        self.assertEqual(msg_mic, {"type": "mic_level", "level": 0.42})
            finally:
                server.stop()

        asyncio.run(_run())


class TestOrchestratorUIParity(unittest.TestCase):
    """Validates orchestrator operates identically with UI enabled and disabled."""

    def test_orchestrator_works_with_ui_disabled(self):
        """Ensures AssistantOrchestrator functions normally when event_bus is None."""
        mock_ollama = MagicMock()
        mock_ollama.stream_sentences.return_value = ["The time is 10:00 AM."]
        mock_tts = MagicMock()
        mock_tts.synthesize.return_value = Path("dummy.wav")
        mock_player = MagicMock()

        orchestrator = AssistantOrchestrator(
            ollama=mock_ollama,
            tts=mock_tts,
            player=mock_player,
            enable_voice_output=False,
            event_bus=None,
        )

        response = orchestrator.process_text_input("what time is it")
        self.assertIn("system time is", response.lower())
        self.assertEqual(orchestrator.state, AssistantState.IDLE)

    def test_orchestrator_fans_out_events_to_bus(self):
        """Ensures that orchestrator state transitions and replies are published to the event bus."""
        bus = HUDEventBus()
        events_received = []
        bus.add_listener(lambda e: events_received.append(e))

        mock_ollama = MagicMock()
        mock_ollama.stream_sentences.return_value = ["System volume set."]

        orchestrator = AssistantOrchestrator(
            ollama=mock_ollama,
            enable_voice_output=False,
            event_bus=bus,
        )

        orchestrator.process_text_input("hello")

        event_types = [e.get("type") for e in events_received]
        self.assertIn("state", event_types)
        self.assertIn("assistant_text", event_types)


if __name__ == "__main__":
    unittest.main()
