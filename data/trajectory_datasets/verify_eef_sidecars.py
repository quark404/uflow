"""Verify saved bounded EEF experiments without reopening any source dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(directory):
    directory = directory.resolve()
    report = json.loads((directory / "results.json").read_text())
    checked = []
    for name, source in report["sources"].items():
        for episode in source["episodes"]:
            if "sidecar" not in episode:
                continue
            path = (directory / episode["sidecar"]).resolve()
            assert path.parent == directory
            assert hashlib.sha256(path.read_bytes()).hexdigest() == episode["sidecar_sha256"]
            with np.load(path, allow_pickle=False) as cache:
                target, valid = cache["eef"], cache["valid"]
                native, native_valid = cache["native_eef"], cache["native_valid"]
                count = len(target)
                assert 2 <= count <= 128 and target.shape == native.shape == valid.shape == native_valid.shape == (count, 7)
                assert valid.dtype == native_valid.dtype == np.bool_
                assert np.isfinite(target).all() and np.isfinite(native).all()
                assert np.all(target[~valid] == 0)
                assert np.all((target[:, 6][valid[:, 6]] >= 0) & (target[:, 6][valid[:, 6]] <= 1))
                np.testing.assert_array_equal(cache["destination_step"], np.arange(count))
                if source["family"] in ("libero", "robocasa"):
                    assert not valid[0].any()
                    np.testing.assert_array_equal(target[1:], native[:-1])
                    np.testing.assert_array_equal(valid[1:], native_valid[:-1])
                    np.testing.assert_array_equal(cache["source_step"], np.arange(count) - 1)
                else:
                    np.testing.assert_array_equal(target, native)
                    np.testing.assert_array_equal(valid, native_valid)
                    np.testing.assert_array_equal(cache["source_step"], np.arange(count))
            checked.append({"source": name, "uuid": episode["uuid"], "file": path.name, "frames": count})
    assert len(checked) == report["summary"]["converted_episodes"] and checked
    evidence = {"status": "passed", "scope": "saved hashes, shapes, finite outputs, gripper bounds, masks and original-step alignment; not physical pose validation",
                "verified_files": len(checked), "verified_frames": sum(item["frames"] for item in checked), "files": checked}
    (directory / "sidecar_verification.json").write_text(json.dumps(evidence, indent=2) + "\n")
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory)))
