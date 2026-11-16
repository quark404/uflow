"""Experimental sampled self-collision guard for the RoboTwin simulator."""

import numpy as np


class SelfCollisionGuard:
    def __init__(self, robot, *, spacing=0.03):
        self.robot = robot
        self.planner = robot.left_mplib_planner.planner
        self.spacing = spacing
        joints = robot.left_entity.get_active_joints()
        names = [joint.get_name() for joint in joints]
        if robot.left_entity is not robot.right_entity or set(names) != set(self.planner.user_joint_names):
            raise ValueError("self-collision guard requires the same complete dual-arm articulation")
        self.source_indices = [names.index(name) for name in self.planner.user_joint_names]
        self.arm_indices = [
            [self.planner.user_joint_names.index(f"{prefix}_joint{index}") for index in range(1, 7)]
            for prefix in ("fl", "fr")
        ]

    def collisions(self, state):
        return {tuple(sorted((collision.link_name1, collision.link_name2)))
                for collision in self.planner.check_for_self_collision(state)}

    def filter(self, current, action):
        full = np.asarray(self.robot.left_entity.get_qpos(), dtype=np.float64)[self.source_indices]
        start_collisions = self.collisions(full)
        safe = np.asarray(action, dtype=np.float64).copy()
        fractions = []
        blocked = []
        for arm, offset in enumerate((0, 7)):
            indices = self.arm_indices[arm]
            start = full.copy()
            delta = safe[offset:offset + 6] - start[indices]
            accepted = 0.0
            rejected = set()
            for fraction in (1.0, 0.5, 0.25, 0.125):
                samples = max(1, int(np.ceil(np.max(np.abs(delta)) * fraction / self.spacing)))
                for distance in np.linspace(0, fraction, samples + 1)[1:]:
                    candidate = start.copy()
                    candidate[indices] += distance * delta
                    new_collisions = self.collisions(candidate) - start_collisions
                    if new_collisions:
                        rejected.update(new_collisions)
                        break
                else:
                    accepted = fraction
                    break
            full[indices] = start[indices] + accepted * delta
            safe[offset:offset + 6] = full[indices]
            if accepted < 1:
                safe[offset + 6] = current[offset + 6]
            fractions.append(accepted)
            blocked.append(sorted(rejected))
        return safe, {"fractions": fractions, "new_collision_pairs": blocked}
