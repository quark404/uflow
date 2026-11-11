"""Opt-in ABC trajectory reader experiments."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
import random
import time

from torch.utils.data import get_worker_info

from juice.data.profiling import attach_data_timings, data_phase, sample_timings
from juice.data.trajectories.catalog import CatalogEpisodes
from juice.train import trajectory_data


def prepare_reference(dataset, task):
    episodes = dataset.episodes
    if (not isinstance(episodes, CatalogEpisodes) or episodes.config["adapter"] != "abc130k_lmdb"
            or len(dataset.cameras) != 1 or episodes.image_read_mode != "batched"):
        raise ValueError("ABC IO experiments require one ABC catalog and batched primary-camera reads")
    reference, _ = episodes.reference_data(task.episode)
    episodes.check_pack(reference)
    context = None if episodes.contexts is None else episodes.contexts[task.episode]
    return reference, context, episodes.adapter


@contextmanager
def temporary_methods(instance, **methods):
    previous = {name: instance.__dict__.get(name) for name in methods}
    existing = set(instance.__dict__) & methods.keys()
    instance.__dict__.update(methods)
    try:
        yield
    finally:
        for name in methods:
            if name in existing:
                instance.__dict__[name] = previous[name]
            else:
                del instance.__dict__[name]


def parallel_sample(dataset, index, executor):
    task = dataset.task_reference(index)
    reference, _, adapter = prepare_reference(dataset, task)
    steps = (task.anchor,) if task.target_step is None else (task.anchor, task.target_step)
    future = executor.submit(adapter.read_images, reference, steps, dataset.cameras[0])
    delivered = False

    def images(*args, **kwargs):
        nonlocal delivered
        result = future.result()
        delivered = True
        return result

    def image(*args, **kwargs):
        return images()[0]

    try:
        with temporary_methods(dataset.episodes, read_image=image, read_images=images):
            return dataset[index]
    finally:
        if not delivered:
            if not future.cancel():
                for item in future.result():
                    item.close()


@contextmanager
def batched_payloads(dataset, indices, executor=None):
    requests = defaultdict(dict)
    adapter = None
    for index in indices:
        task = dataset.task_reference(index)
        reference, context, current_adapter = prepare_reference(dataset, task)
        if adapter is not None and adapter is not current_adapter:
            raise ValueError("batch experiment requires one ABC adapter")
        adapter = current_adapter
        image_path = Path(reference.path) / "image"
        for step in (task.anchor,) if task.target_step is None else (task.anchor, task.target_step):
            requests[str(image_path)][f"{reference.uuid}/{dataset.cameras[0]}/{step}"] = None
        if context is None:
            continue
        shard_size = context["metadata"]["num_steps_per_shard"]
        stride = shard_size or reference.length
        for step in task.action_steps:
            if step >= 0:
                for kind in ("joint_positions", "master_joint_positions"):
                    shard = f"{step // stride}/" if shard_size else ""
                    key = f"{reference.uuid}/{shard}observation/robot_state/{kind}"
                    requests[str(Path(reference.path) / "meta")][key] = None
    store = adapter.store
    original_get, original_many = store.get, store.get_many
    def read_group(group):
        values = {}
        for path, keys in group:
            keys = list(keys)
            payloads = original_many(path, keys, array=True)
            values.update(((path, key), value) for key, value in zip(keys, payloads))
        return values

    if executor is None:
        values = read_group(requests.items())
    else:
        images = [(path, keys) for path, keys in requests.items() if Path(path).name == "image"]
        actions = [(path, keys) for path, keys in requests.items() if Path(path).name == "meta"]
        future = executor.submit(read_group, images)
        try:
            values = read_group(actions)
        finally:
            image_values = future.result()
        values.update(image_values)

    def get(path, key, array=False, optional=False, transaction=None):
        if array and (str(path), key) in values:
            return values[str(path), key]
        return original_get(path, key, array=array, optional=optional, transaction=transaction)

    def get_many(path, keys, *, array=False, transaction=None):
        keys = list(keys)
        if array and all((str(path), key) in values for key in keys):
            return [values[str(path), key] for key in keys]
        return original_many(path, keys, array=array, transaction=transaction)

    with temporary_methods(store, get=get, get_many=get_many):
        yield


def experimental_iterator(stream, mode, record_batch_timing=True):
    info = get_worker_info()
    worker, workers = (info.id, info.num_workers) if info else (0, 1)
    indices = stream.indices_for_slot(worker, workers)
    if not indices:
        raise ValueError("empty trajectory worker partition")
    rng = random.Random(stream.seed + 104729 * (stream.rank * workers + worker + 1))
    proposal = getattr(stream, "_sampling_proposal", None)
    sampler = (trajectory_data._TaskSlotSampler(proposal, stream.dataset, stream.cfg.vla_tasks, indices, rng)
               if proposal is not None and proposal.matches(stream.dataset, stream.cfg.vla_tasks, indices.step) else None)
    if sampler is None:
        firsts, counts, cumulative = trajectory_data.task_partitions(stream.dataset, stream.cfg.vla_tasks, indices)
        partitions = range(len(firsts))

    def select():
        if sampler is not None:
            return sampler.sample()
        partition = rng.choices(partitions, cum_weights=cumulative, k=1)[0]
        return int(firsts[partition]) + indices.step * rng.randrange(int(counts[partition]))

    def decorate(item):
        item["normalization"] = stream.dataset.sources[item["source"]].get("normalization")
        return item

    try:
        if mode == "parallel":
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="abc-image-experiment") as executor:
                sample_number = 0
                while True:
                    enabled = stream.cfg.data_profile_every > 0 and sample_number % stream.cfg.data_profile_every == 0
                    with sample_timings(enabled or stream.cfg.profile_image_io,
                                        image_io=stream.cfg.profile_image_io) as timings:
                        with data_phase("sample_select"):
                            index = select()
                        item = decorate(parallel_sample(stream.dataset, index, executor))
                    attach_data_timings(item, timings, sampled=enabled, image_io=stream.cfg.profile_image_io,
                                        worker=worker, sample_number=sample_number)
                    sample_number += 1
                    yield item
        else:
            pool = (ThreadPoolExecutor(max_workers=1, thread_name_prefix="abc-batch-image")
                    if mode == "combined" else nullcontext(None))
            with pool as executor:
                while True:
                    selected = [select() for _ in range(stream.cfg.micro_batch_size)]
                    started = time.monotonic()
                    with batched_payloads(stream.dataset, selected, executor):
                        elapsed = time.monotonic() - started
                        for position, index in enumerate(selected):
                            item = decorate(stream.dataset[index])
                            if position == 0 and record_batch_timing:
                                item["_data_profile"] = {"batch_prefetch_seconds": elapsed}
                            yield item
    finally:
        stream.dataset.close()


def configure_trajectory_io(mode, record_batch_timing=True):
    if mode not in ("parallel", "batch", "combined"):
        raise ValueError("unknown ABC IO experiment")
    trajectory_data.TrajectoryStream.__iter__ = lambda stream: experimental_iterator(
        stream, mode, record_batch_timing=record_batch_timing)
