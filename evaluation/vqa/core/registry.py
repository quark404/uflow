"""Discover benchmark plugins without changing the runner for new datasets."""

import importlib
import pkgutil
from collections.abc import Mapping

_registry = {}
_discovered = False


def register_benchmark(name):
    def register(cls):
        if name in _registry:
            raise ValueError(f'duplicate VQA benchmark: {name}')
        cls.key = name
        _registry[name] = cls()
        return cls
    return register


def registered_benchmarks():
    global _discovered
    if not _discovered:
        import evaluation.vqa.benchmarks as package
        for module in pkgutil.iter_modules(package.__path__, package.__name__ + '.'):
            importlib.import_module(module.name)
        _discovered = True
    return dict(sorted(_registry.items(), key=lambda item: (item[1].order, item[0])))


def get_benchmark(name):
    return registered_benchmarks()[name]


REFERENCE_COMMIT = "7e5da82244b7420169ebd97fb869e3ce32b8bd0b"


class BenchmarkDefinitions(Mapping):
    """Live view of plugin-owned benchmark definitions."""

    def __getitem__(self, name):
        return get_benchmark(name).definition

    def __iter__(self):
        return iter(registered_benchmarks())

    def __len__(self):
        return len(registered_benchmarks())


BENCHMARKS = BenchmarkDefinitions()


def select_benchmarks(value):
    names = list(BENCHMARKS) if value == "all" else [name.strip() for name in value.split(",")]
    if not names or len(set(names)) != len(names) or set(names) - BENCHMARKS.keys():
        raise ValueError("select the eleven benchmark names or all; VQAv2 supports only vqav2_n1000")
    return names
