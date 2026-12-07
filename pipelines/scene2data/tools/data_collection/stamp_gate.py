"""Strictly increasing frame stamp gate for the 30 Hz collection path."""

import threading


class FrameStampGate:
    """Accept each frame stamp once, in strictly increasing order."""

    def __init__(self):
        self._last_stamp = None
        self._lock = threading.Lock()

    def accept(self, stamp_ns):
        stamp = int(stamp_ns)
        with self._lock:
            if self._last_stamp is not None and stamp <= self._last_stamp:
                return False
            self._last_stamp = stamp
            return True
