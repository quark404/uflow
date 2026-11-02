"""Bounded review I/O without accumulated idle-time credit."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from data.image_text_lmdb.io_budget import ByteLimiter


class ByteLimiterTest(unittest.TestCase):
    def test_idle_time_does_not_accumulate_io_credit(self):
        with patch("data.image_text_lmdb.io_budget.time.monotonic", side_effect=[0.0, 5.0, 20.0, 20.2]), \
             patch("data.image_text_lmdb.io_budget.time.sleep") as sleep:
            limiter = ByteLimiter(100)
            limiter.account(100)
            limiter.account(50)
            limiter.account(25)
        self.assertEqual(limiter.bytes_read, 175)
        delays = [call.args[0] for call in sleep.call_args_list]
        self.assertEqual(len(delays), 3)
        self.assertAlmostEqual(delays[0], 1.0)
        self.assertAlmostEqual(delays[1], 0.5)
        self.assertAlmostEqual(delays[2], 0.55)

    def test_invalid_rate_and_byte_counts_are_rejected(self):
        with self.assertRaises(ValueError):
            ByteLimiter(0)
        limiter = ByteLimiter(100)
        for size in (-1, 0.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                limiter.account(size)
        self.assertEqual(limiter.bytes_read, 0)


if __name__ == "__main__":
    unittest.main()
