"""Offline AIDI submit environment regression. Last modified: 2026-11-27."""

import multiprocessing
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from scripts.launch.aidi_common import prepare_aidi_submit_env


class AIDISubmitEnvironmentTests(unittest.TestCase):
    def test_proxy_free_short_writable_temp_even_with_cached_long_path(self):
        proxies = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
        long_tmp = "/tmp/" + "too-long-" * 16
        original = dict.fromkeys(proxies, "http://proxy.invalid:3128")
        original.update(dict.fromkeys(("TMPDIR", "TMP", "TEMP"), long_tmp))
        process_config = multiprocessing.current_process()._config

        with patch.dict(os.environ, original), patch.object(tempfile, "tempdir", long_tmp), \
                patch.dict(process_config, tempdir=long_tmp):
            with self.assertRaisesRegex(RuntimeError, "simulated submit error"):
                with prepare_aidi_submit_env() as scratch:
                    self.assertTrue(all(name not in os.environ for name in proxies))
                    self.assertLess(len(os.fsencode(scratch)), 20)
                    self.assertEqual(stat.S_IMODE(scratch.stat().st_mode), 0o700)
                    for name in ("TMPDIR", "TMP", "TEMP"):
                        self.assertEqual(Path(os.environ[name]), scratch)
                    self.assertEqual(Path(tempfile.gettempdir()), scratch)
                    (scratch / "write-test").write_text("ok")
                    with multiprocessing.Manager() as manager:
                        self.assertTrue(Path(manager.address).is_relative_to(scratch))
                    raise RuntimeError("simulated submit error")

            self.assertFalse(scratch.exists())
            self.assertEqual({name: os.environ[name] for name in original}, original)
            self.assertEqual(tempfile.tempdir, long_tmp)
            self.assertEqual(process_config["tempdir"], long_tmp)
