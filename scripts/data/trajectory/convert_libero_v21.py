"""Convert a bounded LIBERO-plus sample for local inspection."""

from pathlib import Path

import numpy as np

from juice.dataloader.trajectory.common.libero_v21 import CONTRACT, observed_next_targets, observed_state_to_eef8

def convert_smoke(root, output, indices):
    """Convert a bounded local sample; PyAV validates each frame PTS and camera."""
    import io
    import json
    import pickle
    import lmdb
    import pyarrow.parquet as parquet
    try:
        import av
    except ImportError as error:
        raise RuntimeError('LIBERO-plus video conversion requires installed PyAV with AV1 support') from error

    root, output = Path(root), Path(output).resolve()
    scratch = (Path.home() / 'uflow-scratch/dev-tmp').resolve()
    if not output.is_relative_to(scratch) or output == scratch or output.exists():
        raise ValueError('output must be a new directory within ~/uflow-scratch/dev-tmp')
    if not indices or len(indices) > 3 or len(set(indices)) != len(indices) or min(indices) < 0:
        raise ValueError('smoke conversion requires one to three distinct episode indices')
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v2.1' or info['fps'] != 20:
        raise ValueError('expected LeRobot v2.1 at 20 fps')
    with (root / 'meta/episodes.jsonl').open() as stream:
        episodes = {r['episode_index']: r for r in map(json.loads, stream) if r['episode_index'] in indices}
    with (root / 'meta/tasks.jsonl').open() as stream:
        tasks = {r['task_index']: r['task'] for r in map(json.loads, stream)}
    if set(episodes) != set(indices):
        raise ValueError('episode not found')
    output.mkdir(parents=True, exist_ok=False)
    envs = {}
    def put(tx, key, value):
        if not tx.put(key.encode(), pickle.dumps(value, protocol=4), overwrite=False):
            raise ValueError(f'duplicate LMDB key: {key}')
    try:
        for name in ('index', 'meta', 'image'):
            envs[name] = lmdb.open(str(output / name), map_size=8 << 30)
        lengths = []
        for number, index in enumerate(indices):
            item = episodes[index]
            length = item['length']
            chunk = index // info['chunks_size']
            path = root / info['data_path'].format(episode_chunk=chunk, episode_index=index)
            table = parquet.read_table(path, columns=['observation.state', 'action', 'frame_index',
                                                      'episode_index', 'timestamp', 'task_index'], use_threads=False)
            col = lambda name: np.asarray(table[name].to_pylist())
            if (len(table) != length or not np.array_equal(col('frame_index'), np.arange(length))
                    or not np.all(col('episode_index') == index)
                    or not np.allclose(col('timestamp'), np.arange(length) / 20, atol=1e-5)
                    or len(set(col('task_index'))) != 1):
                raise ValueError(f'episode {index}: misaligned parquet')
            task = tasks[int(col('task_index')[0])]
            if item['tasks'] != [task]:
                raise ValueError(f'episode {index}: task metadata disagree')
            raw = col('observation.state')
            native_action = col('action').astype(np.float32)
            state = observed_state_to_eef8(raw)
            if native_action.shape != (length, 7) or not np.isfinite(native_action).all():
                raise ValueError(f'episode {index}: invalid native action')
            identity = f'libero_plus_{index:06d}'
            with envs['image'].begin(write=True) as images:
                for camera in ('front', 'wrist'):
                    video = root / info['video_path'].format(episode_chunk=chunk, episode_index=index,
                                                              video_key=f'observation.images.{camera}')
                    with av.open(str(video)) as container:
                        stream, = container.streams.video
                        if stream.average_rate != 20 or stream.start_time is None:
                            raise ValueError(f'{video}: invalid video timebase')
                        count = 0
                        for frame in container.decode(stream):
                            if (frame.pts is None or count >= length or
                                    abs(float((frame.pts - stream.start_time) * stream.time_base) - count / 20) > .001):
                                raise ValueError(f'{video}: invalid frame PTS at {count}')
                            with frame.to_image() as image, io.BytesIO() as data:
                                image.save(data, format='PNG', compress_level=3)
                                put(images, f'{identity}/{camera}/{count}', data.getvalue())
                            count += 1
                        if count != length:
                            raise ValueError(f'{video}: video and parquet frame counts disagree')
            with envs['meta'].begin(write=True) as meta:
                put(meta, f'{identity}/meta_data', {'num_steps': length, 'source_episode_index': index,
                                                   'action_contract': CONTRACT})
                put(meta, f'{identity}/camera_names', ['front', 'wrist'])
                put(meta, f'{identity}/camera_mapping', {'top': 'front', 'wrist': 'wrist'})
                put(meta, f'{identity}/instructions', task)
                put(meta, f'{identity}/observation/eef8', state)
                put(meta, f'{identity}/observation/source_state', raw.astype(np.float32))
                put(meta, f'{identity}/action/observed_next_eef8', observed_next_targets(state))
                put(meta, f'{identity}/action/native_delta', native_action)
            with envs['index'].begin(write=True) as tx:
                put(tx, str(number), {'uuid': identity, 'task_name': task, 'num_steps': length})
            lengths.append(length)
        with envs['index'].begin(write=True) as tx:
            put(tx, '__len__', len(indices))
        for env in envs.values():
            env.sync()
        result = {'status': 'local_smoke_only_not_trainable', 'episodes': indices,
                  'lengths': lengths, 'contract': CONTRACT,
                  'action': 'next_observation_proxy_not_native_command', 'cameras': ['front', 'wrist']}
        (output / 'COMPLETED.json').write_text(json.dumps(result, indent=2) + '\n')
        return result
    finally:
        for env in envs.values():
            env.close()


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description='Convert a bounded LIBERO-plus local smoke pack')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, nargs='+', required=True)
    args = parser.parse_args()
    print(json.dumps(convert_smoke(args.root, args.output, args.episodes), indent=2))


if __name__ == '__main__':
    main()
