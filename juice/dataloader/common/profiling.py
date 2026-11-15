"""Opt-in worker-local sampled data timings, carried with the consumed sample."""

from contextlib import contextmanager
from contextvars import ContextVar
import time


_timings = ContextVar("data_timings", default=None)
_image_io = ContextVar("image_io_profile", default=False)


@contextmanager
def sample_timings(enabled, *, image_io=False):
    timings = {} if enabled else None
    token = _timings.set(timings)
    image_token = _image_io.set(image_io)
    started = time.perf_counter() if enabled else None
    try:
        yield timings
    finally:
        if timings is not None:
            timings["sample_total_seconds"] = time.perf_counter() - started
        _timings.reset(token)
        _image_io.reset(image_token)


def image_read_details(**details):
    timings = _timings.get()
    if timings is not None and _image_io.get():
        timings.setdefault("image_reads", []).append(details)


def captured_data_call(function, *args):
    with sample_timings(_timings.get() is not None, image_io=_image_io.get()) as timings:
        result = function(*args)
    return result, timings


def merge_data_timings(source):
    destination = _timings.get()
    if source is None or destination is None:
        return
    for key, value in source.items():
        if key == "sample_total_seconds":
            continue
        if key == "image_reads":
            destination.setdefault(key, []).extend(value)
        else:
            destination[key] = destination.get(key, 0.) + value


def attach_data_timings(item, timings, *, sampled, image_io, worker, sample_number):
    if timings is None or (not sampled and timings["sample_total_seconds"] < .25):
        return
    if image_io:
        timings.update(worker=worker, worker_sample_number=sample_number,
                       sampled=sampled, produced_unix=time.time())
    item["_data_profile"] = timings


@contextmanager
def data_phase(name):
    timings = _timings.get()
    if timings is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        key = f"{name}_seconds"
        timings[key] = timings.get(key, 0.) + time.perf_counter() - started
