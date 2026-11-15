import ast
import json
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("juice", "deployment", "scripts", "evaluation", "examples")


class ProjectLayoutTests(unittest.TestCase):
    def test_vqa_owns_question_answer_and_caption_sources(self):
        for directory in (
            "juice/dataloader/vqa/adapters", "scripts/data/vqa/pretrain",
            "scripts/data/vqa/video", "scripts/data/vqa/packing", "tests/dataloader/vqa",
        ):
            self.assertTrue((ROOT / directory / "__init__.py").is_file(), directory)
        for directory in (
            "juice/dataloader/image_text", "scripts/data/image_text",
            "scripts/data/pretrain", "scripts/data/video_caption", "data/image_text_lmdb",
        ):
            self.assertFalse((ROOT / directory).exists(), directory)

    def test_data_registry_references_resolve(self):
        registry_path = ROOT / "data/vqa/datasets.json"
        registry = json.loads(registry_path.read_text())
        for field in ("processing_info", "trajectory_sources"):
            self.assertTrue((registry_path.parent / registry[field]).is_file(), field)
        self.assertEqual(list((ROOT / "data").glob("*.json")), [])

    def test_agent_guidance_has_one_entry_point(self):
        self.assertIn(".agent/README.md", (ROOT / "AGENTS.md").read_text())
        for relative in (".agent/README.md", ".agent/instructions/engineering.md",
                         ".agent/instructions/runtime.md"):
            self.assertTrue((ROOT / relative).is_file(), relative)

    def test_analysis_skills_replace_the_legacy_report_bundle(self):
        self.assertFalse((ROOT / ".codex/skill/training-report").exists())
        for name in ("debug", "tensorboard", "results-analysis"):
            skill = ROOT / ".codex/skills" / name / "SKILL.md"
            self.assertTrue(skill.is_file(), name)
            self.assertTrue(skill.read_text().startswith("---\n"), name)

    def test_analysis_skills_allow_original_logs_without_events(self):
        for name in ("tensorboard", "results-analysis"):
            content = (ROOT / ".codex/skills" / name / "SKILL.md").read_text()
            self.assertIn("log.jsonl", content, name)
            self.assertIn("validation.jsonl", content, name)

    def test_maintained_document_names_are_short_and_lowercase(self):
        for name in ("architecture", "layout", "roadmap", "install", "loading", "performance", "train", "loss", "actions"):
            self.assertTrue((ROOT / f"docs/{name}.md").is_file(), name)
        for directory in ("docs", "evaluation"):
            for path in (ROOT / directory).rglob("*.md"):
                if any(part.startswith(".") for part in path.relative_to(ROOT / directory).parts):
                    continue
                self.assertTrue(path.name == "README.md" or path.name == path.name.lower(), str(path))
        for name in ("TRAINING_REPORT_20261109.md", "VQAV2_GUIDANCE_ABLATION_20261109.md",
                     "VQAV2_W3_STEPS_1_16_20261109.md"):
            self.assertFalse((ROOT / "evaluation" / name).exists(), name)

    def test_architecture_is_linked_without_the_retired_license_index(self):
        for name in ("README.md", "docs/layout.md"):
            self.assertIn("architecture.md", (ROOT / name).read_text(), name)
        self.assertFalse((ROOT / "THIRD_PARTY_LICENSES.md").exists())
        self.assertTrue((ROOT / "LICENSE").is_file())

    def test_generated_analysis_reports_are_ignored(self):
        self.assertTrue((ROOT / "docs/.report").is_dir())
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "docs/.report/probe.md"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_code_and_tests_have_owners(self):
        self.assertEqual(list((ROOT / "data").rglob("*.py")), [])
        self.assertEqual(list((ROOT / "tests").glob("test_*.py")), [])
        self.assertEqual(list((ROOT / "scripts").glob("*.py")), [ROOT / "scripts/__init__.py"])
        self.assertFalse((ROOT / "juice/dataloader/holobrain_dataset").exists())
        for directory in (
            "juice/model", "juice/training", "juice/dataloader/common",
            "juice/dataloader/vqa",
            "juice/dataloader/trajectory/abc130k",
            "juice/dataloader/trajectory/robotwin",
            "deployment/model_server", "scripts/data/trajectory",
        ):
            self.assertTrue((ROOT / directory / "__init__.py").is_file(), directory)

    def test_dataset_categories_are_packages_not_flat_source_piles(self):
        for registry in ("juice/dataloader/trajectory/sources", "juice/dataloader/vqa/datasets"):
            self.assertEqual({path.name for path in (ROOT / registry).glob("*.py")}, {"__init__.py", "base.py"})
        for category in ("horizon_manipulation", "robotwin", "abc130k", "droid", "table30", "rh20t",
                         "interna1", "agibot", "behavior", "libero", "robocasa"):
            self.assertTrue((ROOT / f"juice/dataloader/trajectory/{category}/__init__.py").is_file())
            self.assertTrue((ROOT / f"data/trajectory/adaptation/{category}/README.md").is_file())
        for category in ("sat", "infovqa", "cambrian10m", "blip3o", "docmatix"):
            self.assertTrue((ROOT / f"juice/dataloader/vqa/{category}/__init__.py").is_file())

    def test_local_import_modules_exist(self):
        for package in PACKAGES:
            for path in (ROOT / package).rglob("*.py"):
                if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT).parts):
                    continue
                for node in ast.walk(ast.parse(path.read_text())):
                    modules = (
                        [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0
                        else [alias.name for alias in node.names] if isinstance(node, ast.Import)
                        else []
                    )
                    for module in modules:
                        if not module or module.split(".")[0] not in PACKAGES:
                            continue
                        target = ROOT / module.replace(".", "/")
                        with self.subTest(path=str(path.relative_to(ROOT)), module=module):
                            self.assertTrue(target.is_dir() or target.with_suffix(".py").is_file())

    def test_nested_tests_are_discoverable(self):
        for path in (ROOT / "tests").rglob("test_*.py"):
            directory = path.parent
            while directory != ROOT:
                self.assertTrue((directory / "__init__.py").is_file(), str(directory))
                directory = directory.parent


if __name__ == "__main__":
    unittest.main()
