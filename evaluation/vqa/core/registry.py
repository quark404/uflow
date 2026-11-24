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

FULL_PROBE_COUNTS = {"mmbench": 4329, "scienceqa_img": 2017, "ai2d": 3088, "mmmu": 805,
                     "okvqa": 5046, "vizwiz": 4319, "realworldqa": 427}
PROTOCOL_EXCLUSIONS = {"mmmu": ("multi_image", "not_multiple_choice"), "realworldqa": ("open_ended",)}


def protocol_scope(name, funnel):
    if name not in PROTOCOL_EXCLUSIONS:
        return None
    counts = funnel.get("dropped_by_reason", {})
    return {"included": "single_image_multiple_choice", "source_questions": funnel.get("total"),
            "uncovered_by_reason": {reason: counts[reason] for reason in PROTOCOL_EXCLUSIONS[name] if reason in counts}}


class BenchmarkDefinitions(Mapping):
    """Live view of plugin-owned benchmark definitions."""

    def __getitem__(self, name):
        return get_benchmark(name).definition

    def __iter__(self):
        return iter(registered_benchmarks())

    def __len__(self):
        return len(registered_benchmarks())


BENCHMARKS = BenchmarkDefinitions()

SUITES = {
    "quick": ("vqav2_n1000", "realworldqa", "robospatial_home"),
    "spatial": ("robospatial_home", "whatsup", "realworldqa"),
    "paper_core": ("vqav2_n1000", "mmstar", "pope", "mme", "mmbench", "robospatial_home", "whatsup", "realworldqa"),
    "full": None,
}


def select_benchmarks(value):
    if value == "all":
        names = [name for name, benchmark in registered_benchmarks().items() if not benchmark.native_probe]
    elif value in SUITES:
        names = list(BENCHMARKS if value == "full" else SUITES[value])
    else:
        names = [name.strip() for name in value.split(",")]
    if not names or len(set(names)) != len(names) or set(names) - BENCHMARKS.keys():
        raise ValueError("select unique benchmark names or a suite; VQAv2 supports only vqav2_n1000")
    return names
