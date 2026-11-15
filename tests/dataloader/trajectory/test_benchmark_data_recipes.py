"""Static checks for benchmark data-selection plans, without remote data access."""

import json
from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[3]
RECIPE_ROOT = ROOT / "data/trajectory/sources/benchmark_recipes"
RECIPE_NAMES = ("libero.yaml", "robotwin2_piper.yaml")


class BenchmarkDataRecipeTests(unittest.TestCase):
    def load_recipe(self, name):
        return yaml.safe_load((RECIPE_ROOT / name).read_text())

    def test_drafts_are_not_claimed_as_launchable(self):
        for name in RECIPE_NAMES:
            with self.subTest(recipe=name):
                recipe = self.load_recipe(name)
                self.assertEqual(recipe["version"], 1)
                self.assertEqual(recipe["kind"], "benchmark_data_recipe")
                self.assertEqual(recipe["status"], "draft_not_launchable")
                for stage in ("pretrain", "posttrain"):
                    self.assertFalse(recipe[stage]["launch_ready"])
                    self.assertTrue(recipe[stage]["required_before_launch"])
                    collection = RECIPE_ROOT / recipe[stage]["catalog_collection"]
                    self.assertTrue(collection.is_file())
                self.assertTrue((RECIPE_ROOT / recipe["inventory"]).is_file())

    def test_pretraining_never_uses_benchmark_demonstrations(self):
        for name in RECIPE_NAMES:
            with self.subTest(recipe=name):
                recipe = self.load_recipe(name)
                isolation = recipe["isolation"]
                self.assertTrue(isolation["same_embodiment_required"])
                self.assertEqual(set(isolation["reserved_source_prefixes"]), {"libero_", "robotwin"})
                for source in recipe["pretrain"]["core_sources"] + recipe["pretrain"]["conditional_sources"]:
                    self.assertFalse(source["name"].startswith(("libero_", "robotwin")))
                self.assertTrue(isolation["split_before_window_expansion"])
                validation = isolation["pretrain_validation"]
                self.assertGreater(validation["fraction"], 0)
                self.assertLess(validation["fraction"], 1)
                self.assertTrue(validation["manifest_required"])
                self.assertFalse(validation["manifest_materialized"])
                evaluation = isolation["benchmark_evaluation"]
                self.assertTrue(evaluation["development_and_final_seeds_disjoint"])
                self.assertFalse(evaluation["final_seeds_used_for_checkpoint_selection"])

    def test_core_sources_are_in_referenced_collections(self):
        inventory = json.loads((ROOT / "data/trajectory/inventory.json").read_text())
        for name in RECIPE_NAMES:
            with self.subTest(recipe=name):
                recipe = self.load_recipe(name)
                pretrain = recipe["pretrain"]
                collection = yaml.safe_load((RECIPE_ROOT / pretrain["catalog_collection"]).read_text())
                available = set(collection.get("sources", inventory["sources"]))
                core_names = [source["name"] for source in pretrain["core_sources"]]
                self.assertEqual(len(core_names), len(set(core_names)))
                self.assertTrue(set(core_names).issubset(available))
                for source in pretrain["core_sources"]:
                    self.assertEqual(source["catalog_status"], "complete")
                    self.assertGreater(source["eligible_train_episodes"], 0)

    def test_libero_expansion_and_suite_isolation(self):
        recipe = self.load_recipe("libero.yaml")
        pretrain = recipe["pretrain"]
        self.assertEqual([source["name"] for source in pretrain["core_sources"]], ["droid"])
        self.assertEqual(sum(source["eligible_train_episodes"] for source in pretrain["core_sources"]),
                         pretrain["core_episode_count_before_validation"])
        all_sources = pretrain["core_sources"] + pretrain["conditional_sources"]
        self.assertEqual(sum(source["eligible_train_episodes"] for source in all_sources), 497682)
        self.assertEqual(pretrain["potential_episode_count_before_dedup_and_validation"], 497682)
        for source in pretrain["conditional_sources"]:
            self.assertIn("single_panda_embodiment_verified", source["promotion_requires"])
        probabilities = pretrain["proposed_source_probabilities_if_all_promoted"]
        self.assertEqual(set(probabilities), {source["name"] for source in all_sources})
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        self.assertTrue(all(probability > 0 for probability in probabilities.values()))
        posttrain = recipe["posttrain"]
        self.assertTrue(posttrain["train_suites_independently"])
        self.assertEqual({group["suite"] for group in posttrain["groups"]}, {"spatial", "object", "goal", "long"})
        self.assertTrue(all(len(group["sources"]) == 1 for group in posttrain["groups"]))
        self.assertEqual({group["sources"][0] for group in posttrain["groups"]},
                         {"libero_spatial", "libero_object", "libero_goal", "libero_10"})
        self.assertEqual(sum(group["eligible_train_episodes"] for group in posttrain["groups"]),
                         posttrain["inventory_total_not_per_model"])

    def test_robotwin_piper_is_not_aloha_leaderboard(self):
        recipe = self.load_recipe("robotwin2_piper.yaml")
        self.assertEqual(recipe["benchmark"]["embodiment"], "dual_arm_piper")
        self.assertFalse(recipe["benchmark"]["comparable_to_default_aloha_50_task_leaderboard"])
        pretrain = recipe["pretrain"]
        self.assertEqual(sum(source["eligible_train_episodes"] for source in pretrain["core_sources"]),
                         pretrain["core_episode_count_before_dedup_and_validation"])
        self.assertEqual(pretrain["core_episode_count_before_dedup_and_validation"], 103479)
        probabilities = pretrain["proposed_source_probabilities"]
        self.assertEqual(set(probabilities), {source["name"] for source in pretrain["core_sources"]})
        self.assertAlmostEqual(sum(probabilities.values()), 1)
        self.assertTrue(all(probability > 0 for probability in probabilities.values()))
        for source in pretrain["conditional_sources"]:
            self.assertIsNone(source["eligible_train_episodes"])
            self.assertTrue(source["promotion_requires"])
        posttrain = recipe["posttrain"]
        self.assertEqual(posttrain["sources"], ["robotwin2_0_piper"])
        selection = posttrain["selection"]
        extension = posttrain["reserved_optional_extension"]
        self.assertTrue(selection["current_collection_requires_additional_pack_filter"])
        self.assertFalse(selection["manifest_materialized"])
        self.assertFalse(extension["enabled"])
        self.assertTrue(extension["report_as_separate_extra_data_experiment"])
        self.assertTrue(set(selection["allowed_pack_basenames"]).isdisjoint(extension["allowed_pack_basenames"]))
        self.assertEqual(selection["eligible_train_episodes"] + extension["eligible_train_episodes"],
                         posttrain["full_source_inventory_episodes"])


if __name__ == "__main__":
    unittest.main()
