"""Deterministic V0.1 candidate holdout tests. Last modified: 2026-12-01."""

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from scripts.data.trajectory.v01_split import (
    catalog_physical_records, catalog_records, deduplicate_physical_records,
    lerobot_v21_records, select_holdout, select_physical_holdout,
)


class StratifiedHoldoutTest(unittest.TestCase):
    def test_physical_dedup_keeps_reserved_split_and_distinct_packs(self):
        rows = [
            {'pack': '/pack/a', 'episode_id': 'same', 'source': 'first', 'split': 'train'},
            {'pack': '/pack/../pack/a', 'episode_id': 'same', 'source': 'alias', 'split': 'val'},
            {'pack': '/pack/b', 'episode_id': 'same', 'source': 'other', 'split': 'train'},
        ]
        result = deduplicate_physical_records(rows)
        self.assertEqual([(row['source'], row['split']) for row in result],
                         [('alias', 'val'), ('other', 'train')])
        self.assertEqual(deduplicate_physical_records(reversed(rows))[1]['split'], 'val')

    def test_physical_holdout_retains_same_id_in_different_packs(self):
        rows = [{'pack': f'/pack/{index}', 'episode_id': 'same', 'task': 'task',
                 'split': 'train'} for index in range(10)]
        rows.append({**rows[0], 'split': 'val'})
        selected, summary = select_physical_holdout('demo', rows)
        self.assertEqual(summary['total_episodes'], 10)
        self.assertEqual(len(selected), 2)
        self.assertEqual(len({row['pack'] for row in selected}), 2)
        self.assertEqual({row['episode_id'] for row in selected}, {'same'})

    def test_default_cap_is_twenty(self):
        rows = [(f'{i}-{j}', f't{i:02}') for i in range(25) for j in range(10)]
        selected, _ = select_holdout('demo', rows)
        self.assertEqual(len(selected), 20)
        self.assertLessEqual(max(sum(r['task'] == task for r in selected)
                                 for task in {r['task'] for r in selected}), 2)
        self.assertEqual(len({r['task'] for r in selected}), 20)

    def test_holdout_pool_uses_full_source_task_counts(self):
        pool = [(f'a{i}', 'a') for i in range(2)] + [('b0', 'b'), ('c0', 'c')]
        selected, summary = select_holdout(
            'demo', pool, task_counts={'a': 12, 'b': 10, 'c': 9})
        self.assertEqual({r['episode_id'] for r in selected}, {'a0', 'a1', 'b0'})
        self.assertEqual(summary['eligible_tasks'], 2)

    def test_strata_threshold_cap_and_order_invariance(self):
        rows = [(f'a{i}', 'a') for i in range(12)] + [(f'b{i}', 'b') for i in range(10)] + [('tiny', 'small'), ('unknown', '')]
        a, summary = select_holdout('demo', rows, min_task_episodes=10, cap=3)
        b, _ = select_holdout('demo', reversed(rows), min_task_episodes=10, cap=3)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3)
        self.assertEqual(summary['skipped_missing_task_episodes'], 1)
        self.assertEqual(summary['skipped_small_task_episodes'], 1)
        self.assertEqual({row['task'] for row in a}, {'a', 'b'})

    def test_robotwin_is_exact_or_fails(self):
        rows = [(f'{i}-{j}', f't{i:02}') for i in range(50) for j in range(10)]
        selected, _ = select_holdout('clean', rows, robotwin=True)
        self.assertEqual(len(selected), 100)
        self.assertEqual({sum(r['task'] == f't{i:02}' for r in selected) for i in range(50)}, {2})
        with self.assertRaisesRegex(ValueError, '50'):
            select_holdout('clean', rows[:-10], robotwin=True)

    def test_duplicates_and_empty_train_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            select_holdout('demo', [('x', 'a'), ('x', 'b')])
        rows = [(str(i), 'a') for i in range(2)]
        selected, _ = select_holdout('demo', rows, min_task_episodes=2, cap=10)
        self.assertEqual(len(selected), 1)

    def test_group_integrity_and_missing_task(self):
        rows = [(f'a{i}', 'a', 'same' if i < 2 else f'g{i}') for i in range(10)]
        selected, _ = select_holdout('demo', rows)
        ids = {row['episode_id'] for row in selected}
        self.assertEqual('a0' in ids, 'a1' in ids)

    def test_unstratified_fallback_is_deterministic_and_group_atomic(self):
        rows = [(f'e{i:02}', '', f'g{i // 2:02}') for i in range(40)]
        selected, summary = select_holdout('droid', rows, unstratified=True)
        reverse, _ = select_holdout('droid', reversed(rows), unstratified=True)
        self.assertEqual(selected, reverse)
        self.assertEqual(len(selected), 20)
        self.assertEqual(summary['selection_policy'], 'unstratified_random')
        self.assertTrue(all(not row['task'] for row in selected))
        ids = {row['episode_id'] for row in selected}
        for i in range(0, 40, 2):
            self.assertEqual(f'e{i:02}' in ids, f'e{i + 1:02}' in ids)
        with self.assertRaises(ValueError):
            select_holdout('droid', [('x', 'known')], unstratified=True)

    def test_pending_libero_plus_is_not_an_action_source(self):
        from juice.dataloader.trajectory.sources import get_source
        source = get_source('libero_plus')
        self.assertEqual(source.family, 'libero_plus')
        self.assertEqual(source.representations, ())

    def test_metadata_inputs_and_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'catalog.sqlite'
            with sqlite3.connect(path) as db:
                db.execute('create table episodes(uuid, task, header, status, split, pack)')
                header = json.dumps({'metadata': {'source_uuid': 'original'}})
                db.execute('insert into episodes values(?,?,?,?,?,?)', ('segment', 'task', header, 'ready', 'train', '/p'))
                db.execute('insert into episodes values(?,?,?,?,?,?)', ('val', '', header, 'ready', 'val', '/p'))
                db.execute('insert into episodes values(?,?,?,?,?,?)', ('test', 'task', header, 'ready', 'test', '/p'))
            self.assertEqual(list(catalog_records(path, group_by_source_uuid=True)),
                             [('segment', 'task', 'original'), ('val', '', 'original')])
            self.assertEqual(list(catalog_records(path, splits=('val',))), [('val', '', 'val')])
            self.assertEqual([row['episode_id'] for row in catalog_physical_records(path)], ['segment', 'val'])
            (root / 'meta').mkdir()
            (root / 'meta/info.json').write_text(json.dumps({'codebase_version': 'v2.1'}))
            (root / 'meta/episodes.jsonl').write_text(json.dumps({'episode_index': 7, 'tasks': ['task']}) + '\n')
            self.assertEqual(list(lerobot_v21_records(root)), [('7', 'task')])


if __name__ == '__main__':
    unittest.main()
