"""RoboTwin EEF7 inverse kinematics in the training URDF coordinate system.

This module does not execute robot commands.  Simulator joint and TCP conventions
must be verified separately before its output can be sent to a robot.
"""

import hashlib
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


TRAINING_URDF_SHA256 = "8259dd23b5997c15807add48ea54fb88ac2debb3654683ce84c141bf1e71c58d"
SIMULATOR_URDF_SHA256 = "097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a"
SIMULATOR_URDF = "/opt/RoboTwin/assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
_JOINT_LIMIT_TOLERANCE = 0.05
_JOINT_LIMIT_EPS = 1e-6


class IKSolutionError(ValueError):
    pass


def _vector(element, attribute, default):
    return np.fromstring(element.get(attribute, default) if element is not None else default, sep=" ")


def _transform(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


class RobotwinEEF7:
    """Solve physical, denormalized dual-arm EEF7 targets using training FK."""

    def __init__(self, urdf_path):
        payload = Path(urdf_path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != TRAINING_URDF_SHA256:
            raise ValueError("RoboTwin training URDF does not match the pinned training contract")
        root = ET.fromstring(payload)
        joints = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
        self.chains, self.limits = [], []
        for prefix in ("fl", "fr"):
            chain, limits = [], []
            child = f"{prefix}_link6_tcp"
            while child in joints:
                joint = joints[child]
                origin = joint.find("origin")
                xyz = _vector(origin, "xyz", "0 0 0")
                rpy = _vector(origin, "rpy", "0 0 0")
                axis = _vector(joint.find("axis"), "xyz", "1 0 0")
                kind = joint.get("type")
                if kind == "revolute":
                    limit = joint.find("limit")
                    limits.append((float(limit.get("lower")), float(limit.get("upper"))))
                chain.append((joint.get("name"), kind,
                              _transform(Rotation.from_euler("xyz", rpy).as_matrix(), xyz), axis))
                child = joint.find("parent").get("link")
            chain.reverse()
            names = [name for name, kind, _, _ in chain if kind != "fixed"]
            if names != [f"{prefix}_joint{index}" for index in range(1, 7)] or child != "footprint":
                raise ValueError("unexpected RoboTwin training FK chain")
            self.chains.append(chain)
            self.limits.append(np.asarray(list(reversed(limits))))

    @staticmethod
    def verify_simulator(path=SIMULATOR_URDF):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SIMULATOR_URDF_SHA256:
            raise ValueError("unverified RoboTwin simulator URDF; do not execute EEF7 IK output")

    def forward(self, arm, joints):
        joints = np.asarray(joints, dtype=np.float64)
        if arm not in (0, 1) or joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("FK requires one arm and six finite joint angles")
        matrix = np.eye(4)
        joint_index = 0
        for _, kind, origin, axis in self.chains[arm]:
            matrix = matrix @ origin
            if kind == "revolute":
                matrix = matrix @ _transform(Rotation.from_rotvec(axis * joints[joint_index]).as_matrix(),
                                             np.zeros(3))
                joint_index += 1
            elif kind != "fixed":
                raise ValueError("unsupported RoboTwin FK joint type")
        return matrix

    def pose_from_joints(self, qpos):
        qpos = np.asarray(qpos)
        output = np.empty(14, dtype=np.float64)
        for arm in (0, 1):
            offset = arm * 7
            pose = self.forward(arm, qpos[offset:offset + 6])
            output[offset:offset + 3] = pose[:3, 3]
            output[offset + 3:offset + 6] = Rotation.from_matrix(pose[:3, :3]).as_rotvec()
            output[offset + 6] = qpos[offset + 6]
        return output

    def eef8_from_joints(self, qpos):
        qpos = np.asarray(qpos)
        output = np.empty(16, dtype=np.float64)
        for arm in (0, 1):
            pose = self.forward(arm, qpos[arm * 7:arm * 7 + 6])
            quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]
            if quaternion[0] < 0:
                quaternion = -quaternion
            offset = arm * 8
            output[offset:offset + 3] = pose[:3, 3]
            output[offset + 3:offset + 7] = quaternion
            output[offset + 7] = qpos[arm * 7 + 6]
        return output

    @staticmethod
    def eef8_to_eef7(action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("EEF8 target must be a finite dual-arm vector")
        output = np.empty(14, dtype=np.float64)
        for arm in (0, 1):
            source, target = arm * 8, arm * 7
            quaternion = action[source + 3:source + 7]
            if np.linalg.norm(quaternion) < 1e-6:
                raise ValueError("predicted EEF8 quaternion has near-zero norm")
            output[target:target + 3] = action[source:source + 3]
            output[target + 3:target + 6] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_rotvec()
            output[target + 6] = action[source + 7]
        return output

    @staticmethod
    def blend_pose(start, target, fraction):
        output = np.asarray(target, dtype=np.float64).copy()
        for offset in (0, 7):
            output[offset:offset + 3] = start[offset:offset + 3] + fraction * (
                target[offset:offset + 3] - start[offset:offset + 3])
            initial = Rotation.from_rotvec(start[offset + 3:offset + 6])
            desired = Rotation.from_rotvec(target[offset + 3:offset + 6])
            output[offset + 3:offset + 6] = (
                initial * Rotation.from_rotvec(fraction * (initial.inv() * desired).as_rotvec())).as_rotvec()
            output[offset + 6] = start[offset + 6] + fraction * (target[offset + 6] - start[offset + 6])
        return output

    def solve(self, action, current_qpos, *, max_joint_delta=0.5, position_tolerance=0.01,
              rotation_tolerance=0.1, max_evaluations=100):
        action = np.asarray(action, dtype=np.float64)
        current_qpos = np.asarray(current_qpos, dtype=np.float64)
        if (action.shape != (14,) or current_qpos.shape != (14,)
                or not np.isfinite(action).all() or not np.isfinite(current_qpos).all()
                or max_joint_delta <= 0 or position_tolerance <= 0 or rotation_tolerance <= 0
                or max_evaluations <= 0):
            raise ValueError("EEF7 and joint inputs must be finite dual-arm vectors with valid limits")
        if np.any((action[[6, 13]] < 0) | (action[[6, 13]] > 1)):
            raise ValueError(f"predicted grippers outside simulator [0,1]: {action[[6, 13]].tolist()}")
        output = np.empty(14, dtype=np.float64)
        diagnostics = []
        for arm in (0, 1):
            offset = arm * 7
            target = action[offset:offset + 7]
            observed = current_qpos[offset:offset + 6]
            target_rotation = Rotation.from_rotvec(target[3:6])
            urdf_lower, urdf_upper = self.limits[arm].T
            if np.any((observed < urdf_lower - _JOINT_LIMIT_TOLERANCE)
                      | (observed > urdf_upper + _JOINT_LIMIT_TOLERANCE)):
                raise ValueError(f"current simulator joints exceed the training URDF limits "
                                 f"by more than {_JOINT_LIMIT_TOLERANCE} rad (arm {arm})")
            lower = np.maximum(observed - max_joint_delta, urdf_lower)
            upper = np.minimum(observed + max_joint_delta, urdf_upper)
            at_limit = (observed <= urdf_lower) | (observed >= urdf_upper)
            start = observed
            if np.any(at_limit):
                start = observed.copy()
                start[at_limit] = np.clip(observed[at_limit], urdf_lower[at_limit] + _JOINT_LIMIT_EPS,
                                          urdf_upper[at_limit] - _JOINT_LIMIT_EPS)
            if np.any((lower >= upper) | (start < lower) | (start > upper)):
                raise ValueError("cannot initialize IK within both training URDF limits and max_joint_delta")
            if np.any(at_limit):
                logging.getLogger(__name__).warning(
                    "Clamped simulator joints to the interior of the training URDF limits (rad): "
                    "indices=%s original=%s clipped=%s", (np.flatnonzero(at_limit) + offset).tolist(),
                    observed[at_limit].tolist(), start[at_limit].tolist())

            def residual(joints):
                pose = self.forward(arm, joints)
                position = pose[:3, 3] - target[:3]
                rotation = (target_rotation.inv() * Rotation.from_matrix(pose[:3, :3])).as_rotvec()
                return np.concatenate((position, rotation))

            scale = np.array([position_tolerance] * 3 + [rotation_tolerance] * 3)
            result = least_squares(lambda joints: residual(joints) / scale, start,
                                   bounds=(lower, upper), max_nfev=max_evaluations)
            error = residual(result.x)
            position_error = float(np.linalg.norm(error[:3]))
            rotation_error = float(np.linalg.norm(error[3:]))
            if not result.success or position_error > position_tolerance or rotation_error > rotation_tolerance:
                raise IKSolutionError(f"arm {arm} IK failed: position={position_error:.6f} m, "
                                      f"rotation={rotation_error:.6f} rad")
            output[offset:offset + 6] = result.x
            output[offset + 6] = target[6]
            diagnostics.append({"position_error_m": position_error, "rotation_error_rad": rotation_error,
                                "max_joint_delta_rad": float(np.max(np.abs(result.x - observed)))})
        return output, diagnostics

    def solve_transition(self, action, current_qpos):
        try:
            output, diagnostics = self.solve(action, current_qpos)
            return output, diagnostics, 1.0
        except IKSolutionError as original_error:
            original = original_error
        action = np.asarray(action, dtype=np.float64)
        current_qpos = np.asarray(current_qpos, dtype=np.float64)
        poses = [self.forward(arm, current_qpos[arm * 7:arm * 7 + 6]) for arm in (0, 1)]
        for fraction in (0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            intermediate = action.copy()
            for arm, pose in enumerate(poses):
                offset = arm * 7
                initial = Rotation.from_matrix(pose[:3, :3])
                desired = Rotation.from_rotvec(action[offset + 3:offset + 6])
                intermediate[offset:offset + 3] = pose[:3, 3] + fraction * (action[offset:offset + 3] - pose[:3, 3])
                intermediate[offset + 3:offset + 6] = (
                    initial * Rotation.from_rotvec(fraction * (initial.inv() * desired).as_rotvec())).as_rotvec()
                intermediate[offset + 6] = np.clip(current_qpos[offset + 6], 0, 1)
            try:
                output, diagnostics = self.solve(intermediate, current_qpos)
                return output, diagnostics, fraction
            except IKSolutionError:
                continue
        raise original
