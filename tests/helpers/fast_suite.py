"""Discover offline tests without process-heavy integrations. Last modified: 2026-12-01."""

import unittest


INTEGRATIONS = (
    "tests.training.test_mixed_loss.MixedDDPTest.test_async_window_matches_sync_adamw_and_collective_order",
    "tests.training.test_mixed_loss.MixedDDPTest.test_prepared_tasks_preserve_global_adamw",
    "tests.training.test_mixed_loss.MixedDDPTest.test_window_micro_partitions_match_global_adamw",
    "tests.training.test_mixed_loss.MixedDDPTest.test_bucket_views_survive_zeroing_and_no_sync_without_changing_gradients",
    "tests.training.test_mixed_loss.MixedDDPTest.test_two_ranks_match_global_batch_with_missing_modalities",
)


def cases(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from cases(test)
        else:
            yield test


def main():
    selected = unittest.TestSuite()
    excluded = set()
    count = 0
    for test in cases(unittest.defaultTestLoader.discover("tests", top_level_dir=".")):
        test_id = test.id()
        integration = next((name for name in INTEGRATIONS if test_id == name or test_id.startswith(name + ".")), None)
        if integration:
            excluded.add(integration)
            count += 1
        else:
            selected.addTest(test)
    if missing := set(INTEGRATIONS) - excluded:
        raise SystemExit("test-fast integration selectors not discovered: " + ", ".join(sorted(missing)))
    print(f"test-fast: excluded {count} process-heavy integration tests", flush=True)
    return 0 if unittest.TextTestRunner(verbosity=0).run(selected).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
