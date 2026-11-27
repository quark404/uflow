"""Versioned LMDB publication contract; historical sources need no receipt."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
import hashlib
from io import BytesIO
from itertools import islice
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import monotonic

from PIL import Image

from juice.dataloader.common.trajectory_cache_io import row_values
from juice.dataloader.trajectory.common.normalization import normalization_parameters
from juice.dataloader.trajectory.common.schema import make_adapter
from juice.dataloader.trajectory.common.storage import HWMStore
from juice.dataloader.trajectory.robomind2 import source as r8
from juice.utils.mosaic import camera_contract


VERSION_MARKER = "LMDB_VERSION.json"
QA_REPORT = "qa_report.json"
NORM_STATS = "norm_stats.json"
RECEIPT = "PUBLISHED.json"
REJECTED_EPISODES = "rejected_episodes.json"
BAD_FRAMES = "bad_frames.json"
SPLIT_MANIFEST = "split_manifest.json"
ROBOCASA_TARGET = "robocasa_target"
ROBOCASA_TARGET_TASKS = 40
BAD_FRAME_FIELDS = ("action_bad_frames", "state_bad_frames", "all_bad_frames")
IMAGE_ENCODING = {"format": "png", "resolution": "original", "storage": "per_camera_frame"}
PHYSICAL_PACK_SPLIT = "physical_pack_split"
LOGICAL_EPISODE_SPLIT = "logical_episode_split"
MEDIA_MOUNTS = (Path("/horizon-bucket/robot_lab"), Path("/horizon-bucket/robot_lab2"))
TRAJECTORY_PUBLICATION_ROOT = MEDIA_MOUNTS[0] / "users/yaoting.huang-labs/trajectory_cleaned"
MEDIA_FIELDS = ("media_root", "media_roots", "media_roots_version")
MEDIA_COMPONENTS = ("index", "meta", "image")
DEFAULT_MEDIA_WORKERS = 4
MAX_MEDIA_WORKERS = 16


def bad_frame_indices(findings):
    masks = {}
    for issue in findings:
        if issue["level"] != "fail":
            continue
        indices = issue.get("frames", ())
        edges = issue.get("destination_frames", ())
        if not (indices or edges):
            return None
        field = f"{issue['array']}_bad_frames"
        steps = masks.setdefault(field if field in BAD_FRAME_FIELDS else "all_bad_frames", set())
        steps.update(indices)
        steps.update(edges)
        steps.update(step - 1 for step in edges)
    return {field: sorted(steps) for field, steps in masks.items()}


def bad_frame_union(masks, *, ignore_initial_action=False):
    return sorted({step for field, steps in masks.items() for step in steps
                   if not (ignore_initial_action and field == "action_bad_frames" and step == 0)})


def bad_frames_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def robocasa_task_key(task):
    key = "".join(character for character in task.casefold() if character.isalnum()) if isinstance(task, str) else ""
    if not key:
        raise ValueError(f"invalid RoboCasa task name: {task!r}")
    return key


def usable_frame_mask(length, masks, fraction, minimum):
    steps = bad_frame_union(masks, ignore_initial_action=True)
    return (bool(masks) and len(steps) / length < fraction
            and max(right - left - 1 for left, right in zip((-1, *steps), (*steps, length))) >= minimum)


def reject_published_xyz_stats(source_name, representations):
    if isinstance(representations, dict) and "xyz_stats" in representations:
        raise ValueError(f"{source_name}: legacy xyz_stats cannot be combined with published norm_stats.json")


def eef8_publication_contract(source):
    from juice.dataloader.trajectory.common.conversion import (
        source_contract, validate_robocasa_osc, validate_source_conversion,
    )
    from juice.dataloader.trajectory.common.representation import AGIBOT_DROPPED_BODY_DIMS

    coordinates = source["representations"]
    options = source["options"]
    name = source["name"]
    reject_published_xyz_stats(name, coordinates)
    if "osc" in coordinates:
        validate_robocasa_osc(name, coordinates, options)
        if source["camera_layout"] != "single_top" or source["adapter"] != "hwm_representation_lmdb":
            raise ValueError(f"{name}: OSC EEF8 publication requires the single-top representation adapter")
        return coordinates
    frame = {key: coordinates[key] for key in ("frame", "common_from_base", "calibration_provenance")}
    validate_source_conversion({**frame, "type": "hwm_source_tcp_v1"}, options["family"], name, options.get("setting_type"))
    pinned = source_contract(name)
    if pinned["kind"] != "joint_fk" or pinned["family"] == "behavior":
        raise ValueError(f"{name}: published EEF8 requires a pinned arm-only joint FK/TCP contract")
    recipe = pinned["kinematics"]
    links = recipe["arm_link_keys"]
    fingers = recipe.get("finger_keys", [[] for _ in links])
    offsets = recipe.get("ee_to_gripper", [None for _ in links])
    projection = {}
    if name == "agibot":
        if (frame["frame"] != "base" or list(map(len, links)) != [7, 7, 2]
                or fingers != [["Link7_l_tcp"], ["Link7_r_tcp"], []] or any(offset is not None for offset in offsets)):
            raise ValueError("AgiBot EEF8 requires two pinned TCPs and the body chain in base frame")
        projection = {"dropped_body_dims": list(AGIBOT_DROPPED_BODY_DIMS),
                      "gripper_encoding": "hwm_affine_to_unit_aperture_0_closed_1_open_unclipped",
                      "native_gripper_scale_shift": [pinned["joint_min_max"][index] for index in (7, 15)]}
    elif any(not (finger or offset is not None) for finger, offset in zip(fingers, offsets)):
        raise ValueError(f"{name}: published EEF8 requires one TCP per arm")
    if name in r8.SOURCES:
        arm_joints = r8.SOURCES[name].arm_joints
        if (frame["frame"] != "base" or source["camera_layout"] != "single_top"
                or source["adapter"] != "hwm_representation_lmdb" or list(map(len, links)) != [arm_joints, arm_joints]
                or coordinates["action"] != "eef8" or coordinates["state"] != "eef8"):
            raise ValueError(f"{name}: requires two pinned TCPs in the source base and single-top EEF8")
        projection["r8"] = pinned["r8"]
    if "rotation_branch" in coordinates:
        raise ValueError(f"{name}: published EEF8 requires one TCP per arm and only its bound p1/p99 statistics")
    if hashlib.sha256(Path(recipe["urdf_path"]).read_bytes()).hexdigest() != recipe["urdf_sha256"]:
        raise ValueError(f"{name}: URDF content disagrees with the pinned SHA-256")
    return {**frame, **projection, "urdf_sha256": recipe["urdf_sha256"],
            "tcp": {"arm_link_keys": links, "finger_keys": fingers, "ee_to_gripper": offsets,
                    "joint_ids": recipe.get("arm_joint_id"), "joint_names": recipe.get("arm_joint_names")}}


def atomic_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def episode_camera_mapping(encoded, cameras, identity):
    mapping = json.loads(encoded) if encoded is not None else None
    if (not isinstance(mapping, dict) or set(mapping) != set(cameras)
            or any(not isinstance(physical, str) or not physical for physical in mapping.values())
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError(f"{identity}: invalid catalog camera mapping for {tuple(cameras)}")
    return mapping


def valid_camera_receipt(receipt, version, cameras, logical):
    if "camera_ids_by_view" not in receipt and "camera_ids_by_view" not in version:
        return set(receipt.get("camera_mapping", {})) == set(cameras)
    inventory = receipt.get("camera_ids_by_view")
    return (logical and "camera_mapping" not in receipt and isinstance(inventory, dict)
            and inventory == version.get("camera_ids_by_view") and set(inventory) == set(cameras)
            and all(isinstance(ids, list) and ids and all(isinstance(physical, str) and physical for physical in ids)
                    and ids == sorted(set(ids)) for ids in inventory.values()))


def logical_media_roots(metadata, *, publication_root, mounts=None):
    mounts = MEDIA_MOUNTS if mounts is None else mounts
    if "media_roots" in metadata:
        roots = metadata["media_roots"]
        if (type(metadata.get("media_roots_version")) is not int or metadata["media_roots_version"] != 1
                or "media_root" in metadata or not isinstance(roots, list) or not roots):
            raise ValueError("unsupported logical publication media_roots contract")
    else:
        if "media_roots_version" in metadata or "media_root" not in metadata:
            raise ValueError("missing logical publication media root")
        roots = [metadata["media_root"]]
    if any(not isinstance(value, str) or not value for value in roots):
        raise ValueError("logical publication requires nonempty media root paths")
    paths = tuple(map(Path, roots))
    resolved = tuple(path.resolve() for path in paths)
    excluded = (TRAJECTORY_PUBLICATION_ROOT, TRAJECTORY_PUBLICATION_ROOT.resolve(), publication_root.resolve())
    if (len(set(resolved)) != len(paths) or any(not path.is_absolute() or ".." in path.parts
            or not any(path.is_relative_to(mount) for mount in mounts)
            or any(path.is_relative_to(root) for root in excluded) for path in (*paths, *resolved))):
        raise ValueError("media roots must be independent historical directories within approved Bucket mounts")
    return paths, resolved, excluded


def resolve_logical_media_pack(root, pack, roots, resolved_roots, excluded):
    def within(path, bases):
        return (path.is_absolute() and ".." not in path.parts
                and any(path.is_relative_to(base) and path != base for base in bases)
                and not any(path.is_relative_to(base) for base in excluded))

    real_pack = pack.resolve()
    if not within(pack, roots) or not within(real_pack, resolved_roots):
        raise ValueError(f"{root}: pack outside declared media roots: {pack}")
    pack_roots = tuple(base for base in resolved_roots if real_pack.is_relative_to(base))
    component_targets = {}
    directories = []
    for component in MEDIA_COMPONENTS:
        directory = real_pack / component
        path = directory / "data.mdb"
        real_directory, real_path = directory.resolve(), path.resolve()
        if not within(real_directory, resolved_roots) or not within(real_path, resolved_roots):
            raise ValueError(f"{root}: unreadable media {path}: outside declared media roots")
        if not any(real_directory.is_relative_to(base) and real_path.is_relative_to(base) for base in pack_roots):
            component_targets[component] = {"directory": str(real_directory), "data_mdb": str(real_path)}
        directories.append((real_directory, real_path))
    return real_pack, component_targets, directories


def validate_logical_media_packs(root, receipt, catalog_packs):
    import lmdb

    roots = logical_media_roots(receipt, publication_root=root)
    versioned = "media_roots" in receipt
    records = receipt["packs"]
    declared = [Path(row["path"]) for row in records]
    catalog_paths = {path for _, path in (row_values(row, "split", "path") for row in catalog_packs)}
    if len(set(declared)) != len(declared) or set(map(str, declared)) != catalog_paths:
        raise ValueError(f"{root}: logical catalog packs do not match the read-only media inventory")

    resolved = set()
    with closing(HWMStore()) as store:
        for record, pack in zip(records, declared):
            real_pack, component_targets, directories = resolve_logical_media_pack(root, pack, *roots)
            if real_pack in resolved:
                raise ValueError(f"{root}: duplicate resolved media pack: {real_pack}")
            resolved.add(real_pack)
            if versioned and record.get("resolved_path") != str(real_pack):
                raise ValueError(f"{root}: undeclared or changed pack target: {pack}")
            if component_targets != (record.get("component_targets", {}) if versioned else {}):
                raise ValueError(f"{root}: undeclared or changed component target: {pack}")
            for directory, path in directories:
                try:
                    if not directory.is_dir() or not path.is_file():
                        raise OSError("missing LMDB directory or data.mdb")
                    with store.transaction(directory) as transaction:
                        if not transaction.stat()["entries"]:
                            raise OSError("empty LMDB database")
                except (OSError, lmdb.Error) as error:
                    raise ValueError(f"{root}: unreadable media {path}: {error}") from error
    return set(map(str, declared))


def read_publication(root, source, layout):
    root = Path(root)
    if not (root / RECEIPT).is_file():
        raise ValueError(f"{root}: missing {RECEIPT}; do not index or load an unpublished LMDB version")
    receipt = json.loads((root / RECEIPT).read_text())
    version = json.loads((root / VERSION_MARKER).read_text())
    version_id = version["version"]
    split_policy = receipt.get("split_policy", PHYSICAL_PACK_SPLIT)
    logical = split_policy == LOGICAL_EPISODE_SPLIT
    encoding = version.get("image_encoding")
    _, cameras = camera_contract(layout)
    if (version["schema"] != 1 or version["source"] != source or version["camera_layout"] != layout
            or split_policy not in (PHYSICAL_PACK_SPLIT, LOGICAL_EPISODE_SPLIT)
            or version.get("split_policy", PHYSICAL_PACK_SPLIT) != split_policy
            or encoding != receipt.get("image_encoding")
            or encoding not in (IMAGE_ENCODING, {**IMAGE_ENCODING, "format": "jpeg"} if logical else IMAGE_ENCODING)
            or receipt.get("version") != version_id or receipt.get("status") != "complete"
            or receipt.get("source_name") != source or receipt.get("camera_layout") != layout
            or not valid_camera_receipt(receipt, version, cameras, logical) or not receipt.get("packs")):
        raise ValueError(f"{root}: publication receipt and source contract disagree")
    if logical:
        if ({key: receipt[key] for key in MEDIA_FIELDS if key in receipt}
                != {key: version[key] for key in MEDIA_FIELDS if key in version}
                or set(receipt.get("splits", {})) != {"train", "val"}):
            raise ValueError(f"{root}: logical publication requires an independent media root and train/val splits")
        logical_media_roots(receipt, publication_root=root)
        training = receipt["splits"]["train"]
    else:
        training = {key: sum(row[key] for row in receipt["packs"] if row["split"] == "train")
                    for key in ("episodes", "frames")}
    stats = json.loads((root / NORM_STATS).read_text())
    representation = receipt.get("representation", "joint")
    eef = receipt.get("eef8_contract")
    osc = "osc" in (eef or {})
    frame_digest = stats.get("bad_frames_sha256")
    train_frames = receipt.get("clean_train_frames", training["frames"])
    if (representation not in ("joint", "eef8") or representation != version.get("representation", "joint")
            or representation != stats.get("representation", "joint")
            or (representation == "eef8") != (eef is not None)
            or eef != version.get("eef8_contract") or eef != stats.get("eef8_contract")
            or (frame_digest is not None) != (root / BAD_FRAMES).is_file()
            or (frame_digest is not None and not logical) or (eef is not None and not logical)
            or ((frame_digest is not None or eef is not None) and stats.get("action_trailing_skip", 0) != 0)
            or (eef is not None and (receipt.get("holdout_uuids") != stats.get("holdout_uuids")
                                    or receipt.get("holdout_uuids") != version.get("holdout_uuids")))
            or ("clean_train_frames" in receipt) != (frame_digest is not None)
            or type(train_frames) is not int or not 0 < train_frames <= training["frames"]):
        raise ValueError(f"{root}: publication representation or bad_frames contract disagrees")
    if (not (root / QA_REPORT).is_file() or stats.get("version") != version_id
            or stats.get("fit_split") != "train"
            or stats.get("episode_count") != training["episodes"]
            or stats.get("frame_count") != train_frames
            or (logical and (stats.get("percentiles") != [1, 99] or not (root / REJECTED_EPISODES).is_file()))):
        raise ValueError(f"{root}: missing or mismatched publication QA/normalization metadata")
    if source in r8.SOURCES:
        from juice.dataloader.trajectory.common.conversion import source_contract

        if (eef is None or eef.get("r8") != source_contract(source)["r8"] or frame_digest is None
                or layout != "single_top" or receipt.get("camera_ids_by_view") != {"top": [r8.SOURCES[source].camera]}
                or type(stats.get("action_leading_skip")) is not int or stats["action_leading_skip"] != 1):
            raise ValueError(f"{root}: invalid {source} EEF8 destination contract")
    if osc:
        from juice.dataloader.trajectory.common.conversion import ROBOCASA_OSC_SOURCES, robocasa_osc_coordinates

        if (source not in ROBOCASA_OSC_SOURCES or eef != robocasa_osc_coordinates() or layout != "single_top"
                or receipt.get("camera_ids_by_view") != {"top": [eef["osc"]["top_camera"]]}
                or frame_digest is None or receipt.get("bad_frames_sha256") != frame_digest
                or version.get("bad_frames_sha256") != frame_digest
                or version.get("split_manifest_sha256") != receipt.get("split_manifest_sha256")):
            raise ValueError(f"{root}: invalid published RoboCasa OSC or mask contract")
        robocasa_split_manifest(root, receipt, stats, json.loads((root / QA_REPORT).read_text()))
    elif (root / SPLIT_MANIFEST).exists() or any("split_manifest_sha256" in item for item in (receipt, stats, version)):
        raise ValueError(f"{root}: a RoboCasa split manifest requires the explicit OSC contract")
    for kind in ("action", "state"):
        fitted = stats[f"{kind}_stats"]
        resolved, scale, shift = normalization_parameters(fitted["normalization"])
        if (resolved["mode"] != "hwm_affine" or resolved["provenance"].get("lmdb_version") != version_id
                or resolved["provenance"].get("method") != "train_robust_minmax_v1"
                or resolved["provenance"].get("clipping") is not False
                or (logical and fitted.get("frame_count") != train_frames)):
            raise ValueError(f"{root}: invalid published {kind} normalization")
        if eef is not None and (scale.numel() not in (8, 16) or not (scale.reshape(-1, 8)[:, 3:7] == 1).all()
                                or not (shift.reshape(-1, 8)[:, 3:7] == 0).all()):
            raise ValueError(f"{root}: EEF8 quaternion channels must have identity normalization")
        if (source == "agibot" or source in r8.SOURCES) and eef is not None and (
                scale.numel() != 16 or not (scale[[7, 15]] == 0.5).all() or not (shift[[7, 15]] == 0.5).all()):
            raise ValueError(f"{root}: {source} EEF8 requires two arm slots with unit-aperture normalization")
        if osc and (scale.numel() != 8 or scale[7] != 0.5 or shift[7] != 0.5):
            raise ValueError(f"{root}: RoboCasa OSC EEF8 requires one arm slot with unit-aperture normalization")
    if not osc:
        receipt.pop("bad_frames_sha256", None)
    return receipt, stats


def check_publication_packs(root, receipt, split_packs):
    allowed = {(row["split"], str(Path(root) / row["path"])) for row in receipt["packs"]}
    selected = {(split, str(path)) for split, path in (row_values(row, "split", "path") for row in split_packs)}
    for split in {split for split, _ in selected}:
        if {pair for pair in selected if pair[0] == split} != {pair for pair in allowed if pair[0] == split}:
            raise ValueError(f"{root}: catalog pack selection differs from the published {split} split")


def robocasa_split_manifest(root, receipt, stats, qa):
    manifest = json.loads((root / SPLIT_MANIFEST).read_text())
    digest = bad_frames_digest(manifest)
    tasks, blocked = manifest.get("target_task_keys"), manifest.get("excluded_target_episodes")
    holdout = manifest.get("holdout_uuids")
    if (any(item.get("split_manifest_sha256") != digest for item in (receipt, stats, qa))
            or manifest.get("schema") != 1 or manifest.get("source") != receipt["source_name"]
            or manifest.get("version") != receipt["version"] or manifest.get("target_source") != ROBOCASA_TARGET
            or not isinstance(tasks, list) or len(tasks) != ROBOCASA_TARGET_TASKS
            or tasks != sorted({robocasa_task_key(task) for task in tasks})
            or not isinstance(blocked, dict) or any(not uuid or task not in tasks for uuid, task in blocked.items())
            or holdout != receipt["holdout_uuids"] or holdout != qa["holdout_uuids"]
            or set(blocked) & set(holdout) or qa.get("excluded_target_episodes") != len(blocked)):
        raise ValueError(f"{root}: invalid or mismatched RoboCasa split manifest")
    return set(tasks), set(blocked)


def check_logical_catalog(root, receipt, stats, catalog_packs, episodes):
    declared_paths = validate_logical_media_packs(root, receipt, catalog_packs)
    qa = json.loads((root / QA_REPORT).read_text())
    osc = "osc" in (receipt.get("eef8_contract") or {})
    row_routes = receipt["source_name"] in r8.SOURCES
    if row_routes and (type(stats.get("action_leading_skip")) is not int or stats["action_leading_skip"] != 1):
        raise ValueError(f"{root}: RoboMind2 r8 statistics must exclude the initial unlabelled destination")
    target_tasks, target_excluded = robocasa_split_manifest(root, receipt, stats, qa) if osc else (set(), set())
    rejected = set(json.loads((root / REJECTED_EPISODES).read_text()))
    if (qa["version"] != receipt["version"] or rejected != set(qa["rejected_episodes"])
            or rejected != set(stats["rejected_episodes"])):
        raise ValueError(f"{root}: QA, normalization and rejected episodes disagree")
    fit_digest = stats.get("bad_frames_sha256")
    masked = {}
    if fit_digest is not None:
        manifest = json.loads((root / BAD_FRAMES).read_text())
        if (not isinstance(manifest, dict) or manifest.get("schema") != 2 or manifest.get("source") != receipt["source_name"]
                or manifest.get("version") != receipt["version"] or manifest != qa.get("bad_frames")):
            raise ValueError(f"{root}: bad_frames identity disagrees with QA")
        if bad_frames_digest(manifest) != fit_digest:
            raise ValueError(f"{root}: bad_frames disagree with the normalization fit")
        masked = manifest.get("episodes")
        fraction, minimum = manifest.get("max_bad_fraction"), manifest.get("minimum_clean_steps")
        if (not isinstance(masked, dict) or type(fraction) not in (int, float) or not 0 < fraction < 1
                or type(minimum) is not int or minimum < 2):
            raise ValueError(f"{root}: invalid bad_frames policy")
        failures = {identity: steps for identity, issues in qa["findings"].items()
                    if (steps := bad_frame_indices(issues)) != {}}
        if (set(failures) != rejected | masked.keys() or rejected & masked.keys()
                or any(steps != failures[identity] for identity, steps in masked.items())):
            raise ValueError(f"{root}: bad_frames and rejected episodes must account for all QA failures")
    elif "bad_frames" in qa:
        raise ValueError(f"{root}: QA requires an explicit bad_frames publication contract")
    identities = {"train": set(), "val": set()}
    frames = dict.fromkeys(identities, 0)
    seen = set()
    clean_train_frames = 0
    camera_ids = receipt.get("camera_ids_by_view")
    actual_ids = {camera: set() for camera in camera_ids} if camera_ids is not None else None
    columns = ("split", "pack", "uuid", "length", "status", "camera_mapping")
    for row in episodes:
        values = row_values(row, *columns, *(("task",) if osc else ()))
        split, pack, uuid, length, status, encoded_mapping = values[:-1] if osc else values
        if osc and (uuid in target_excluded or (split == "train" and robocasa_task_key(values[-1]) in target_tasks)):
            raise ValueError(f"{root}: RoboCasa target task escaped the frozen train split: {uuid!r}")
        if uuid in seen:
            raise ValueError(f"{root}: duplicate episode UUID {uuid!r} in logical catalog")
        if uuid in rejected:
            raise ValueError(f"{root}: rejected episode {uuid!r} in logical catalog")
        if not uuid or split not in identities or pack not in declared_paths or length < 2 or status != "ready":
            raise ValueError(f"{root}: invalid episode row {uuid!r} in logical catalog")
        if actual_ids is not None:
            for camera, physical in episode_camera_mapping(encoded_mapping, actual_ids, uuid).items():
                actual_ids[camera].add(physical)
        seen.add(uuid)
        identities[split].add(uuid)
        frames[split] += length
        masks = masked.get(uuid, {})
        if uuid in masked and (not isinstance(masks, dict)
                               or set(masks) - set(BAD_FRAME_FIELDS)
                               or any(not isinstance(steps, list) or not steps
                                      or any(type(step) is not int or not 0 <= step < length for step in steps)
                                      or any(left >= right for left, right in zip(steps, steps[1:]))
                                      for steps in masks.values())
                               or not usable_frame_mask(length, masks, fraction, minimum)):
            raise ValueError(f"{root}: invalid bad_frames for episode {uuid!r}")
        if split == "train":
            steps = bad_frame_union(masks)
            clean_train_frames += length - len(r8.excluded_destinations(steps) if row_routes else steps)
    if actual_ids is not None and {camera: sorted(ids) for camera, ids in actual_ids.items()} != camera_ids:
        raise ValueError(f"{root}: physical camera inventory differs from the catalog")
    holdout = set(qa["holdout_uuids"])
    not_ready = set(qa["holdout_not_in_ready_catalog"])
    excluded = stats["excluded_non_train"]
    if ((receipt.get("representation") == "eef8" and receipt.get("holdout_uuids") != sorted(holdout))
            or not not_ready <= holdout or seen & not_ready or set(excluded) != holdout - not_ready
            or set(excluded.values()) - {"holdout", "val"}
            or identities["train"] & holdout or identities["val"] != holdout - rejected - not_ready):
        raise ValueError(f"{root}: holdout identities disagree with the QA and normalization manifests")
    fitted_ids = stats["fit_episode_ids"]
    if set(fitted_ids) != identities["train"] or len(fitted_ids) != len(identities["train"]):
        raise ValueError(f"{root}: normalization fit identities differ from the train catalog")
    if (len(seen) != qa["accepted_episodes"] or sum(frames.values()) != qa["accepted_frames"]
            or any(not ids or receipt["splits"][split] != {"episodes": len(ids), "frames": frames[split]}
                   for split, ids in identities.items())):
        raise ValueError(f"{root}: logical catalog episode or frame counts differ from the publication")
    if (not masked.keys() <= seen or clean_train_frames != stats["frame_count"]
            or (fit_digest is not None and qa.get("accepted_clean_frames") !=
                sum(frames.values()) - sum(len(bad_frame_union(masks)) for masks in masked.values()))):
        raise ValueError(f"{root}: bad_frames or clean train frame counts differ from the catalog")
    return {(receipt["source_name"], identity): {field: tuple(steps) for field, steps in masks.items()}
            for identity, masks in masked.items()}


def validate_camera_frames(store, pack, identity, length, mapping, cameras):
    with store.transaction(pack / "image") as images, images.cursor() as cursor:
        for camera in cameras:
            prefix = f"{identity}/{mapping[camera]}/".encode()
            seen = bytearray(length)
            count = 0
            if cursor.set_range(prefix):
                for key in cursor.iternext(keys=True, values=False):
                    if not key.startswith(prefix):
                        break
                    suffix = key[len(prefix):]
                    if (not suffix.isdigit() or (len(suffix) > 1 and suffix.startswith(b"0"))
                            or (step := int(suffix)) >= length):
                        raise ValueError(f"{identity}: invalid {camera} frame key {key!r}")
                    seen[step] = 1
                    count += 1
            if count != length:
                missing = f"{prefix.decode()}{seen.index(0)}"
                raise ValueError(f"{identity}: {camera} has {count} image frames; expected {length}; "
                                 f"missing frame key {missing!r}")


def _validate_media_pack(config, pack, episodes, cameras, image_format, stop):
    pack = Path(pack)
    started = monotonic()
    frame_keys = 0
    try:
        with closing(make_adapter(config["adapter"], config)) as adapter:
            store = adapter.store
            for reference, mapping in episodes:
                if stop.is_set():
                    return
                if config["name"] in r8.SOURCES:
                    r8.verify_reference(store.get(pack / "index", reference.key), reference)
                if adapter.read_metadata(reference)["metadata"]["camera_mapping"] != mapping:
                    raise ValueError(f"{reference.uuid}: catalog camera mapping disagrees with the source metadata")
                storage_mapping = ({camera: f"rgb_{physical}" for camera, physical in mapping.items()}
                                   if config["options"]["family"] == "behavior" else mapping)
                validate_camera_frames(store, pack, reference.uuid, reference.length, storage_mapping, cameras)
                frame_keys += reference.length * len(cameras)
            if stop.is_set():
                return
            directory = pack / "image"
            with store.transaction(directory) as transaction, transaction.cursor() as cursor:
                cursor.first()
                payload = store.get(directory, cursor.key().decode(), transaction=transaction)
                with Image.open(BytesIO(payload)) as image:
                    if image.format.lower() != image_format:
                        raise ValueError(f"{directory}: first frame does not match declared {image_format}")
                    image.verify()
    except Exception as error:
        raise ValueError(f"media pack {pack}: {error}") from error
    return len(episodes), frame_keys, monotonic() - started


def validate_media_packs(config, packs, episodes, cameras, image_format, *, workers=DEFAULT_MEDIA_WORKERS):
    """Verify every retained camera key and close each pack before reporting completion."""
    if type(workers) is not int or workers < 1:
        raise ValueError("media verification workers must be a positive integer")
    by_pack = {pack: [] for pack in packs}
    for reference, mapping in episodes:
        by_pack[reference.path].append((reference, mapping))
    total = len(by_pack)
    workers = min(workers, MAX_MEDIA_WORKERS, total)
    stop = Event()
    started = monotonic()
    completed = episodes_done = frames_done = 0

    def check(pack, pack_episodes):
        return _validate_media_pack(config, pack, pack_episodes, cameras, image_format, stop)

    def progress(pack, result):
        nonlocal completed, episodes_done, frames_done
        episode_count, frames, elapsed = result
        completed += 1
        episodes_done += episode_count
        frames_done += frames
        print(f"media_verify [{completed}/{total}] pack={json.dumps(str(pack))} episodes={episode_count} "
              f"frames={frames} elapsed={elapsed:.3f}s cum_frames={frames_done}", flush=True)

    if workers <= 1:
        for pack, pack_episodes in by_pack.items():
            progress(pack, check(pack, pack_episodes))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            remaining = iter(enumerate(by_pack.items()))
            pending = {}

            def submit(count):
                for order, (pack, pack_episodes) in islice(remaining, count):
                    pending[pool.submit(check, pack, pack_episodes)] = order, pack

            try:
                submit(workers)
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=pending.__getitem__):
                        _, pack = pending.pop(future)
                        progress(pack, future.result())
                    submit(len(done))
            finally:
                stop.set()
                for future in pending:
                    future.cancel()
    print(f"media_verify complete packs={total} episodes={episodes_done} frames={frames_done} "
          f"elapsed={monotonic() - started:.3f}s", flush=True)
