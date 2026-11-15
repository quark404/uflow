"""Pace candidate I/O without accumulating unused bandwidth credit."""

from __future__ import annotations

import time


class ByteLimiter:
    def __init__(self, bytes_per_second):
        if bytes_per_second <= 0:
            raise ValueError("byte rate must be positive")
        self.rate = bytes_per_second
        self.bytes_read = 0
        self.next_available = time.monotonic()

    def account(self, size):
        if type(size) is not int or size < 0:
            raise ValueError("byte count must be a non-negative integer")
        self.bytes_read += size
        now = time.monotonic()
        self.next_available = max(now, self.next_available) + size / self.rate
        delay = self.next_available - now
        if delay > 0:
            time.sleep(delay)
