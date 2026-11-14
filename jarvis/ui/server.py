"""
Local loopback HTTP and WebSocket server for the JARVIS Visual HUD interface.
Built with aiohttp, strictly bound to 127.0.0.1 (safe in offline mode), running
in its own background thread.
"""

import asyncio
from pathlib import Path
import socket
import threading
import time
from typing import Any

from aiohttp import WSMsgType, web

from config import settings
from jarvis.ui.events import HUDEventBus, hud_event_bus
from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.ui.server")


def find_available_port(host: str = "127.0.0.1", default_port: int = 8765) -> int:
    """Checks if default_port is free; if not, finds an available dynamic port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, default_port))
            return default_port
        except OSError:
            s.bind((host, 0))
            return s.getsockname()[1]


class HUDServer:
    """
    Background aiohttp server serving the HUD interface at '/' and real-time
    WebSocket event stream at '/ws'.
    """

    def __init__(
        self,
        event_bus: HUDEventBus | None = None,
        port: int | None = None,
        mode: str = "hybrid",
        html_path: Path | None = None,
    ) -> None:
        self.host = "127.0.0.1"  # Strict loopback binding only
        self.requested_port = port or settings.hud_port
        self.actual_port: int = self.requested_port
        self.mode = mode
        self.event_bus = event_bus or hud_event_bus
        self.html_path = html_path or (settings.base_dir / "ui" / "index.html")

        self.current_state = "IDLE"
        self._clients: set[web.WebSocketResponse] = set()
        self._clients_lock = threading.Lock()

        self._app: web.Application | None = None
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._is_running = False

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.actual_port}"

    def update_state(self, state: str) -> None:
        """Tracks the latest assistant state to send to newly connecting clients."""
        self.current_state = state

    async def _handle_index(self, request: web.Request) -> web.Response:
        """Serves the self-contained voice_hud ui/index.html."""
        if not self.html_path.is_file():
            return web.Response(
                text="<h1>HUD Error: ui/index.html not found.</h1>",
                content_type="text/html",
                status=404,
            )
        try:
            content = self.html_path.read_text(encoding="utf-8")
            return web.Response(text=content, content_type="text/html")
        except Exception as e:
            return web.Response(text=f"Error reading HUD page: {e}", status=500)

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        """WebSocket handler streaming real-time events to the HUD page."""
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)

        with self._clients_lock:
            self._clients.add(ws)

        logger.debug(f"HUD WebSocket client connected from {request.remote}")

        # Send current state and operational mode immediately on connection
        try:
            await ws.send_json({"type": "state", "state": self.current_state})
            await ws.send_json({"type": "info", "mode": self.mode})
        except Exception as e:
            logger.debug(f"Error sending initial HUD handshake: {e}")

        try:
            async for msg in ws:
                # The HUD page never sends commands; ignore any incoming messages
                if msg.type == WSMsgType.ERROR:
                    logger.debug(f"HUD WebSocket error: {ws.exception()}")
        finally:
            with self._clients_lock:
                self._clients.discard(ws)
            logger.debug("HUD WebSocket client disconnected.")

        return ws

    async def _event_dispatcher(self) -> None:
        """Background coroutine reading from the EventBus and broadcasting to WebSockets."""
        while not self._stop_event.is_set():
            # Run get_event in thread executor to avoid blocking the asyncio loop
            event = await self._loop.run_in_executor(None, self.event_bus.get_event, 0.05)
            if not event or self._stop_event.is_set():
                continue

            # Update cached state if state event
            if event.get("type") == "state" and "state" in event:
                self.current_state = str(event["state"])

            # Broadcast to all connected clients
            with self._clients_lock:
                clients = list(self._clients)

            if not clients:
                continue

            dead_clients: list[web.WebSocketResponse] = []
            for ws in clients:
                if ws.closed:
                    dead_clients.append(ws)
                    continue
                try:
                    await ws.send_json(event)
                except Exception:
                    dead_clients.append(ws)

            if dead_clients:
                with self._clients_lock:
                    for dc in dead_clients:
                        self._clients.discard(dc)

    def _run_server(self) -> None:
        """Runs the aiohttp server on a dedicated event loop in a background thread."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

        self._app = web.Application()
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/ws", self._handle_ws)

        self.actual_port = find_available_port(self.host, self.requested_port)
        self._runner = web.AppRunner(self._app)
        self._loop.run_until_complete(self._runner.setup())

        self._site = web.TCPSite(self._runner, self.host, self.actual_port)
        self._loop.run_until_complete(self._site.start())

        logger.info(f"Visual HUD Server active at http://{self.host}:{self.actual_port}")

        # Start the event dispatcher task
        dispatcher_task = self._loop.create_task(self._event_dispatcher())

        try:
            self._loop.run_forever()
        finally:
            dispatcher_task.cancel()
            self._loop.run_until_complete(self._cleanup())
            self._loop.close()

    async def _cleanup(self) -> None:
        """Closes all WebSockets and shuts down the aiohttp runner."""
        with self._clients_lock:
            for ws in list(self._clients):
                await ws.close(code=1000, message=b"Server shutting down")
            self._clients.clear()

        if self._runner:
            await self._runner.cleanup()

    def start(self) -> None:
        """Starts the HUD server in a daemon background thread."""
        if self._is_running:
            return

        self._is_running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_server, name="JarvisHUDServer", daemon=True)
        self._thread.start()

        # Wait briefly for actual_port to be bound
        start_wait = time.time()
        while time.time() - start_wait < 1.0:
            if self._site and self._site._server:
                break
            time.sleep(0.02)

    def stop(self) -> None:
        """Stops the HUD server and closes loop."""
        if not self._is_running:
            return

        logger.info("Stopping Visual HUD Server...")
        self._is_running = False
        self._stop_event.set()

        if self._loop and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        logger.info("Visual HUD Server stopped.")
