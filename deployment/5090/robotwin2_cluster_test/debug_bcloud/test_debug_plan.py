"""Checks for isolated failure-reproduction plan. Last modified: 2026-11-16."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
from debug_plan import build_cases, CONTROL_INSTRUCTION, NORMALIZED_INSTRUCTION


class DebugPlanTest(unittest.TestCase):
    def test_exact_cases_and_one_change_text_control(self):
        cache = {'tasks': {f'demo_clean/{task}': list(range(100000, 100100)) for task in (
            'dump_bin_bigbin', 'put_object_cabinet', 'place_bread_skillet', 'open_microwave',
            'click_bell', 'place_object_basket', 'blocks_ranking_rgb', 'place_mouse_pad')}}
        cases = build_cases(cache)
        self.assertEqual(len(cases), 4)
        self.assertEqual([len(c) for c in cases], [2, 2, 2, 2])
        self.assertEqual(cases[0][0], {'mode': 'demo_clean', 'task': 'dump_bin_bigbin',
                                      'offset': 6, 'seed': 100006})
        self.assertEqual(CONTROL_INSTRUCTION.replace('<', '').replace('>', ''), NORMALIZED_INSTRUCTION)

    def test_expert_probe_preserves_seed_and_runs_expert_without_model(self):
        events = []

        class FakeEnv:
            plan_success = True

            def setup_demo(self, **kwargs):
                events.append(('setup', kwargs))

            def play_once(self):
                events.append(('play',))

            def check_success(self):
                return False

            def close_env(self):
                events.append(('close',))

        upstream = types.ModuleType('eval_policy')
        upstream.eval_function_decorator = lambda *_: None
        upstream.parse_args_and_config = lambda: {}
        upstream.main = lambda _: upstream.eval_policy('dump_bin_bigbin', FakeEnv(), {}, None, 0)
        path = Path(__file__).with_name('expert_driver.py')
        with mock.patch.dict(sys.modules, {'eval_policy': upstream}):
            spec = importlib.util.spec_from_file_location('test_expert_driver', path)
            driver = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(driver)
        out = io.StringIO()
        with mock.patch.object(driver, 'local_embodiment'), mock.patch.object(driver.os, '_exit',
                side_effect=SystemExit), mock.patch.dict(os.environ,
                {'UFLOW_DEBUG_EXPERT_SEED': '100011', 'ROBOTWIN_EVAL_RESULT_ROOT': '/tmp/unused'}), \
                contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            driver.main()
        self.assertEqual(events[0][1]['seed'], 100011)
        self.assertEqual(events[0][1]['render_freq'], 0)
        self.assertEqual(events[-1], ('close',))
        self.assertIn('"expert_valid": false', out.getvalue())


if __name__ == '__main__':
    unittest.main()
