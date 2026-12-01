"""Build deterministic, episode-level V0.1 holdout candidates before publication.

This selects identities only; a candidate is not a published split, task index, or
train-fitted normalization.  Callers must supply a verified grouping identity
when multiple catalog rows originate from the same recording.
"""

from collections import Counter, defaultdict
from contextlib import closing
import argparse
import json
from pathlib import Path
import random
import sqlite3


def deduplicate_physical_records(records):
    """Keep one row per resolved pack and episode, prioritizing reserved splits.

    Equal episode IDs in different packs are not evidence of shared identity.
    Independently converted copies still require a separate provenance audit.
    """
    priority = {'train': 0, 'val': 1, 'holdout': 2, 'test': 3}
    unique = {}
    for record in records:
        identity = (str(Path(record['pack']).resolve()), record['episode_id'])
        previous = unique.get(identity)
        if previous is None or priority[record['split']] > priority[previous['split']]:
            unique[identity] = record
    return list(unique.values())


def catalog_records(path, *, group_by_source_uuid=False, splits=('train', 'val')):
    """Read published catalog identities without creating SQLite sidecars."""
    if not splits or any(split not in ('train', 'val') for split in splits):
        raise ValueError('catalog candidate splits must be train and/or val')
    uri = Path(path).resolve().as_uri() + '?mode=ro&immutable=1'
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute(
            "SELECT uuid, task, header FROM episodes "
            f"WHERE status='ready' AND split IN ({','.join('?' for _ in splits)}) ORDER BY uuid",
            tuple(splits))
        for uuid, task, header in rows:
            group = json.loads(header)['metadata']['source_uuid'] if group_by_source_uuid else uuid
            yield uuid, task, group


def catalog_physical_records(path, *, group_by_source_uuid=False, splits=('train', 'val')):
    """Read candidate rows with physical identity and their existing split."""
    if not splits or any(split not in ('train', 'val') for split in splits):
        raise ValueError('catalog candidate splits must be train and/or val')
    uri = Path(path).resolve().as_uri() + '?mode=ro&immutable=1'
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        rows = connection.execute(
            "SELECT uuid, task, header, pack, split FROM episodes "
            f"WHERE status='ready' AND split IN ({','.join('?' for _ in splits)}) ORDER BY uuid",
            tuple(splits))
        for uuid, task, header, pack, split in rows:
            yield {'episode_id': uuid, 'task': task, 'pack': pack, 'split': split,
                   'group': json.loads(header)['metadata']['source_uuid'] if group_by_source_uuid else None}


def lerobot_v21_records(root):
    """Read episode/task identities from LeRobot v2.1 metadata, without media."""
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    if info.get('codebase_version') != 'v2.1':
        raise ValueError('expected LeRobot v2.1 metadata')
    with (root / 'meta/episodes.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            tasks = row['tasks']
            yield str(row['episode_index']), tasks[0] if len(tasks) == 1 else ''


def select_holdout(source, records, *, seed=4242, min_task_episodes=10, cap=20, robotwin=False,
                   unstratified=False, task_counts=None):
    """Select up to two per task, optionally using full-source task counts for eligibility.

    The candidate pool may be only the existing holdout; task_counts must then
    describe the full source rather than this deliberately small pool.
    """
    if (not isinstance(source, str) or not source or type(seed) is not int or seed < 0
            or type(min_task_episodes) is not int or min_task_episodes < 2
            or type(cap) is not int or cap < 1 or type(robotwin) is not bool
            or type(unstratified) is not bool or (unstratified and robotwin)):
        raise ValueError('invalid holdout selection settings')
    groups, seen = defaultdict(list), set()
    for row in records:
        if len(row) not in (2, 3):
            raise ValueError('records must contain episode id, task, and optional group')
        episode, task = row[:2]
        group = row[2] if len(row) == 3 else episode
        if not isinstance(episode, str) or not episode or not isinstance(task, str) or not isinstance(group, str) or not group:
            raise ValueError('episode and group identities must be nonempty strings, and task must be a string')
        if episode in seen:
            raise ValueError(f'{source}: duplicate episode identity: {episode}')
        seen.add(episode)
        groups[group].append((episode, task.strip()))
    if unstratified:
        if any(task for items in groups.values() for _, task in items):
            raise ValueError('unstratified fallback requires missing task metadata')
        candidates = sorted((group, sorted(episode for episode, _ in items))
                            for group, items in groups.items())
        random.Random(f'{seed}:{source}').shuffle(candidates)
        result = []
        for group, ids in candidates:
            if len(result) + len(ids) <= cap:
                result.extend({'source': source, 'episode_id': episode, 'task': '', 'group': group}
                              for episode in ids)
        result.sort(key=lambda row: row['episode_id'])
        return result, {'total_episodes': len(seen), 'eligible_tasks': 0,
                        'selected_episodes': len(result), 'selected_tasks': 0,
                        'skipped_missing_task_episodes': len(seen) - len(result),
                        'missing_task_episodes': len(seen),
                        'skipped_mixed_group_episodes': 0, 'skipped_small_task_episodes': 0,
                        'selection_policy': 'unstratified_random'}
    by_task, unknown, mixed = defaultdict(list), 0, 0
    for group, items in groups.items():
        tasks = {task for _, task in items}
        if '' in tasks:
            unknown += len(items)
        elif len(tasks) != 1:
            mixed += len(items)
        else:
            by_task[next(iter(tasks))].append((group, sorted(episode for episode, _ in items)))
    pool_sizes = {task: sum(len(items) for _, items in values) for task, values in by_task.items()}
    sizes = pool_sizes if task_counts is None else {task: task_counts.get(task, 0) for task in by_task}
    eligible = {task: values for task, values in by_task.items() if sizes[task] >= min_task_episodes}
    if robotwin and len(eligible) != 50:
        raise ValueError(f'{source}: RoboTwin needs exactly 50 eligible tasks, got {len(eligible)}')
    rng = random.Random(f'{seed}:{source}')
    tasks = sorted(eligible)
    rng.shuffle(tasks)
    candidates = {}
    for task in tasks:
        candidates[task] = sorted(eligible[task])
        rng.shuffle(candidates[task])
    counts, result = Counter(), []
    limit = 100 if robotwin else cap
    # Round-robin gives each task one group before allocating any second group.
    for task in tasks * 2:
        if counts[task] >= 2 or len(result) >= limit:
            continue
        for group, ids in candidates[task]:
            if (counts[task] + len(ids) <= 2 and len(result) + len(ids) <= limit
                    and (task_counts is not None or sizes[task] - counts[task] - len(ids) >= 1)):
                result.extend({'source': source, 'episode_id': episode, 'task': task, 'group': group} for episode in ids)
                counts[task] += len(ids)
                candidates[task].remove((group, ids))
                break
    if robotwin and (len(result) != 100 or any(counts[task] != 2 for task in tasks)):
        raise ValueError(f'{source}: cannot select 2 episodes for each of 50 tasks without splitting groups')
    result.sort(key=lambda row: row['episode_id'])
    return result, {'total_episodes': len(seen), 'eligible_tasks': len(eligible),
                    'selected_episodes': len(result), 'selected_tasks': len(counts),
                    'skipped_missing_task_episodes': unknown, 'skipped_mixed_group_episodes': mixed,
                    'skipped_small_task_episodes': sum(size for task, size in pool_sizes.items() if task not in eligible)}


def select_physical_holdout(source, records, **kwargs):
    """Select candidates after deduplicating pack/episode identities."""
    records = deduplicate_physical_records(records)
    identities = {}
    rows = []
    for record in records:
        pack = str(Path(record['pack']).resolve())
        key = json.dumps([pack, record['episode_id']], ensure_ascii=False)
        identities[key] = (pack, record['episode_id'], record['split'])
        rows.append((key, record['task'], record.get('group') or key))
    selected, summary = select_holdout(source, rows, **kwargs)
    for row in selected:
        key = row['episode_id']
        row['pack'], row['episode_id'], row['original_split'] = identities[key]
        if row['group'] == key:
            row['group'] = row['episode_id']
    return selected, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--catalog')
    inputs.add_argument('--lerobot-v21')
    parser.add_argument('--group-by-source-uuid', action='store_true')
    parser.add_argument('--unstratified-existing-val', action='store_true',
                        help='sample only existing val rows lacking tasks; retain all other old val rows')
    parser.add_argument('--robotwin', action='store_true')
    parser.add_argument('--seed', type=int, default=4242)
    parser.add_argument('--min-task-episodes', type=int, default=10)
    parser.add_argument('--cap', type=int, default=20)
    args = parser.parse_args()
    if args.group_by_source_uuid and not args.catalog:
        parser.error('--group-by-source-uuid requires --catalog')
    if args.unstratified_existing_val and (not args.catalog or args.robotwin):
        parser.error('--unstratified-existing-val requires a non-RoboTwin catalog')
    options = dict(seed=args.seed, min_task_episodes=args.min_task_episodes,
                   cap=args.cap, robotwin=args.robotwin, unstratified=args.unstratified_existing_val)
    if args.catalog:
        records = catalog_physical_records(args.catalog, group_by_source_uuid=args.group_by_source_uuid,
                                           splits=('val',) if args.unstratified_existing_val else ('train', 'val'))
        selected, summary = select_physical_holdout(args.source, records, **options)
    else:
        selected, summary = select_holdout(args.source, lerobot_v21_records(args.lerobot_v21), **options)
    print(json.dumps({'status': 'candidate_only_not_for_training', 'summary': summary,
                      'validation_episodes': selected}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
