"""
Single-instance application guard to prevent multiple JARVIS processes
from running concurrently and conflicting over audio devices or commands.
"""

import atexit
import sys
from typing import Any

from jarvis.utils.logger import get_logger

logger = get_logger("jarvis.utils.lock")

ERROR_ALREADY_EXISTS = 183


class SingleInstanceLock:
    """
    Ensures that only a single instance of the application is running.
    On Windows, uses a named Win32 Mutex which is automatically destroyed
    or released by the OS even if the process crashes or is killed.
    """

    def __init__(self, mutex_name: str = "Local\\JarvisVoiceAssistantSingleInstanceLock") -> None:
        self.mutex_name = mutex_name
        self._handle: Any = None
        self._acquired = False

    @property
    def is_acquired(self) -> bool:
        """Returns True if the lock is currently held by this instance."""
        return self._acquired

    def acquire(self) -> bool:
        """
        Attempts to acquire the single instance lock.

        Returns:
            True if lock was acquired (this is the only running instance).
            False if another instance is already running.
        """
        if self._acquired:
            return True

        if sys.platform == "win32":
            try:
                import ctypes
                self._handle = ctypes.windll.kernel32.CreateMutexW(None, True, self.mutex_name)
                last_error = ctypes.windll.kernel32.GetLastError()
                if last_error == ERROR_ALREADY_EXISTS:
                    logger.debug(f"Mutex '{self.mutex_name}' already held by another process.")
                    if self._handle:
                        ctypes.windll.kernel32.CloseHandle(self._handle)
                        self._handle = None
                    return False
                self._acquired = True
                atexit.register(self.release)
                return True
            except Exception as e:
                logger.warning(f"Failed to create Windows mutex for single instance guard: {e}")
                return True
        else:
            self._acquired = True
            return True

    def release(self) -> None:
        """Releases the lock handle."""
        if not self._acquired:
            return

        if sys.platform == "win32" and self._handle:
            try:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            finally:
                self._handle = None

        self._acquired = False

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
