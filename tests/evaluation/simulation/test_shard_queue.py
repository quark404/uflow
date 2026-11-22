"""Shard claiming and receipt persistence. Last modified: 2026-11-22."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.simulation.runners.ledger import Ledger
from evaluation.simulation.runners.manifest import build_manifest
from evaluation.simulation.runners.shard_queue import ShardQueue, pending_shards


class ShardQueueTest(unittest.TestCase):
    def test_workers_claim_every_shard_exactly_once(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = ShardQueue(directory, range(75))

            def work(worker):
                claimed = []
                while (shard := queue.claim(str(worker))) is not None:
                    claimed.append(shard)
                return claimed

            with ThreadPoolExecutor(max_workers=8) as executor:
                claims = [shard for result in executor.map(work, range(8)) for shard in result]
            self.assertEqual(len(claims), 75)
            self.assertEqual(sorted(claims), list(range(75)))

    def test_receipts_are_independent_and_survive_claim_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            queue = ShardQueue(directory, [0, 1])
            self.assertEqual(queue.claim("gpu0-client0"), 0)
            queue.write_receipt("gpu0-client0", 0, {
                "mode": "demo_clean", "task": "adjust_bottle", "seed": 12,
                "status": "policy_fail", "instruction": "turn the bottle",
            })
            self.assertEqual(queue.claim("gpu1-client0"), 1)
            queue.recover_claims()
            self.assertEqual(queue.claim("new-worker"), 0)
            receipts = list(Path(directory).glob("receipts/*/*.json"))
            self.assertEqual(len(receipts), 1)
            self.assertEqual(json.loads(receipts[0].read_text())["status"], "policy_fail")

    def test_receipt_reconciliation_is_idempotent_through_retry(self):
        manifest = build_manifest({"tasks": {"demo_clean/adjust_bottle": list(range(100))}},
                                  tasks=["adjust_bottle"], modes=["clean"], seeds=[0, 1])
        with tempfile.TemporaryDirectory() as directory:
            queue = ShardQueue(directory, [0])
            failed = queue.write_receipt("worker0", 0, {
                "mode": "demo_clean", "task": "adjust_bottle", "seed": 0,
                "status": "policy_fail", "instruction": "turn the bottle",
            })
            error = queue.write_receipt("worker1", 0, {
                "mode": "demo_clean", "task": "adjust_bottle", "seed": 1,
                "status": "env_error", "error": "setup failed",
            })
            with Ledger(Path(directory) / "ledger.sqlite", manifest) as ledger:
                ledger.apply_receipt(failed)
                ledger.apply_receipt(error)
                ledger.retry_errors()
                ledger.apply_receipt(failed)
                ledger.apply_receipt(error)
                self.assertEqual([row["seed"] for row in pending_shards(manifest, ledger.rows())[0]], [1])
                self.assertEqual(ledger.rows()[0]["instruction"], "turn the bottle")
                retried = queue.write_receipt("worker1", 0, {
                    "mode": "demo_clean", "task": "adjust_bottle", "seed": 1,
                    "status": "success", "instruction": "turn it",
                })
                ledger.apply_receipt(retried)
                self.assertEqual([row["status"] for row in ledger.rows()], ["policy_fail", "success"])

    def test_strict_receipt_requires_planned_seed_and_instruction(self):
        manifest = build_manifest({"tasks": {"demo_clean/adjust_bottle": list(range(100))}},
                                  tasks=["adjust_bottle"], modes=["clean"], seeds=[0])
        with tempfile.TemporaryDirectory() as directory:
            queue = ShardQueue(directory, [0])
            base = {"mode": "demo_clean", "task": "adjust_bottle", "seed": 0}
            changed_seed = queue.write_receipt("worker", 0, {
                **base, "actual_seed": 1, "status": "success", "instruction": "turn",
            })
            missing_instruction = queue.write_receipt("worker", 0, {
                **base, "status": "policy_fail",
            })
            with Ledger(Path(directory) / "ledger.sqlite", manifest) as ledger:
                with self.assertRaisesRegex(ValueError, "seed"):
                    ledger.apply_receipt(changed_seed)
                with self.assertRaisesRegex(ValueError, "instruction"):
                    ledger.apply_receipt(missing_instruction)
                self.assertEqual(ledger.rows()[0]["status"], "pending")


if __name__ == "__main__":
    unittest.main()
