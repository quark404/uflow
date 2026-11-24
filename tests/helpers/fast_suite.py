"""Discover offline tests without process-heavy integrations. Last modified: 2026-11-24."""

import unittest


INTEGRATIONS = (
    "tests.dataloader.common.test_compact_vqa.CompactVQATest.test_distributed_helpers_and_conversion_error_propagation",
    "tests.dataloader.common.test_data_preparation.DataPreparationTest.test_three_rank_equivalence_single_scan_errors_and_restart",
    "tests.dataloader.common.test_preparation_handoff.PreparationHandoffTests.test_collective_preparation_then_smaller_training_group",
    "tests.dataloader.trajectory.test_collection_task_cache.CollectionTaskCacheTest.test_two_rank_preparation_and_reuse",
    "tests.dataloader.trajectory.test_trajectory_catalog.TrajectoryCatalogTest.test_distributed_preparation_shares_only_checked_immutable_pack_set",
    "tests.dataloader.trajectory.test_trajectory_task_cache.TrajectoryTaskCacheTest.test_two_rank_preparation_and_reuse",
    "tests.deployment.gpu5090.test_cluster_5090.Cluster5090Test.test_preflight_then_preparation_share_one_default_group_under_torchrun",
    "tests.deployment.h20.test_cluster_storage.ClusterStorageTests.test_node_local_and_shared_resume_on_cpu",
    "tests.deployment.h20.test_cluster_storage.ClusterStorageTests.test_reinitialization_uses_fresh_keys_in_persistent_agent_store",
    "tests.evaluation.simulation.test_campaign_integration.CampaignIntegrationTest",
    "tests.evaluation.simulation.test_process_cleanup.ProcessCleanupTest",
    "tests.training.test_eef8_diagnostics.EEF8DiagnosticsTests.test_two_rank_diagnostics_reduce_even_when_one_rank_has_no_targets",
    "tests.training.test_language_alignment.AlignedTrainingTest.test_two_rank_accumulation_supports_either_domain_last",
    "tests.training.test_mixed_loss.MixedDDPTest",
    "tests.training.test_tensorboard_logging.TensorBoardEventsTests.test_http_dashboard_reads_startup_live_metrics_and_resume",
    "tests.training.test_training_validation.TrainingValidationTests.test_distributed_validation_handles_empty_shards_without_forward_collectives",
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
