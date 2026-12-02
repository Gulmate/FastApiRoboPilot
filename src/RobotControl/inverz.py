import time
from pathlib import Path
from threading import Lock
from typing import Iterable, Sequence

import mujoco
import numpy as np

from RobotControl.mujocoViewer import open_g1_mujoco_window
from RobotControl.g1Control import initialize_arm_controller

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber

from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

class target:
    position: np.ndarray
    orientation: np.ndarray

class G1_29_ArmIK:
    """MuJoCo-based damped-least-squares IK solver for both G1 arms."""

    JOINT_COUNT = 14
    ARM_JOINT_NAMES = (
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    )

    END_EFFECTOR_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link")

    HAND_OFFSETS = (
        np.array([0.0415, 0.003, 0.0]),
        np.array([0.0415, -0.003, 0.0]),
    )
    
    current_joint_positions: np.ndarray = np.zeros(JOINT_COUNT)

    def __init__(
        self,
        model_path=None,
        max_iterations=100,
        position_tolerance=1e-4,
        orientation_tolerance=1e-3,
        damping=1e-3,
    ):
        if model_path is None:
            model_path = (
                Path(__file__).resolve().parents[2]
                / "models"
                / "unitree_robots"
                / "g1"
                / "g1_29dof.xml"
            )
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.max_iterations = max_iterations
        self.position_tolerance = position_tolerance
        self.orientation_tolerance = orientation_tolerance
        self.damping = damping
        self._joint_ids = [
            self._find_id(mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.ARM_JOINT_NAMES
        ]
        self._qpos_addresses = [
            self.model.jnt_qposadr[joint_id] for joint_id in self._joint_ids
        ]
        self._dof_addresses = [
            self.model.jnt_dofadr[joint_id] for joint_id in self._joint_ids
        ]
        self._body_ids = [
            self._find_id(mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self.END_EFFECTOR_BODIES
        ]

    def _find_id(self, object_type, name):
        object_id = mujoco.mj_name2id(self.model, object_type, name)
        if object_id < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return object_id

    """ def solve_ik(
        self,
        left_wrist_pose,
        right_wrist_pose,
        current_q: Sequence[float],
        current_dq: Sequence[float],
    ):
        self._validate_vector(current_q, "current_q")
        self._validate_vector(current_dq, "current_dq")
        targets = (
            self._parse_pose(left_wrist_pose),
            self._parse_pose(right_wrist_pose),
        )

        q = np.asarray(current_q, dtype=float).copy()
        self._set_arm_q(q)
        mujoco.mj_forward(self.model, self.data)

        for _ in range(self.max_iterations):
            error, jacobian = self._task_error_and_jacobian(targets)
            if (
                np.linalg.norm(error[0:3]) <= self.position_tolerance
                and np.linalg.norm(error[3:6]) <= self.orientation_tolerance
                and np.linalg.norm(error[6:9]) <= self.position_tolerance
                and np.linalg.norm(error[9:12]) <= self.orientation_tolerance
            ):
                return q.tolist(), [0.0] * self.JOINT_COUNT

            system = jacobian @ jacobian.T
            system += (self.damping**2) * np.eye(system.shape[0])
            delta_q = jacobian.T @ np.linalg.solve(system, error)
            delta_q = np.clip(delta_q, -0.15, 0.15)
            q = self._clip_to_joint_limits(q + delta_q)
            self._set_arm_q(q)
            mujoco.mj_forward(self.model, self.data)

        raise RuntimeError("IK did not converge for the requested wrist poses")
 """
    def _set_arm_q(self, q):
        for address, value in zip(self._qpos_addresses, q):
            self.data.qpos[address] = value

    def _clip_to_joint_limits(self, q):
        clipped = q.copy()
        for index, joint_id in enumerate(self._joint_ids):
            if self.model.jnt_limited[joint_id]:
                lower, upper = self.model.jnt_range[joint_id]
                clipped[index] = np.clip(clipped[index], lower, upper)
        return clipped

    def _task_error_and_jacobian(self, targets):
        error = np.zeros(12)
        jacobian = np.zeros((12, self.JOINT_COUNT))

        for arm_index, (target_position, target_rotation) in enumerate(targets):
            body_id = self._body_ids[arm_index]
            body_rotation = self.data.xmat[body_id].reshape(3, 3)
            point = self.data.xpos[body_id] + body_rotation @ self.HAND_OFFSETS[arm_index]
            jacobian_position = np.zeros((3, self.model.nv))
            jacobian_rotation = np.zeros((3, self.model.nv))
            mujoco.mj_jac(
                self.model,
                self.data,
                jacobian_position,
                jacobian_rotation,
                point,
                body_id,
            )

            current_rotation = body_rotation
            rotation_error = self._rotation_vector(
                target_rotation @ current_rotation.T
            )
            row = arm_index * 6
            error[row : row + 3] = target_position - point
            error[row + 3 : row + 6] = rotation_error
            start = arm_index * 7
            end = start + 7
            for joint_index, dof_address in enumerate(self._dof_addresses[start:end]):
                column = start + joint_index
                jacobian[row : row + 3, column] = jacobian_position[:, dof_address]
                jacobian[row + 3 : row + 6, column] = jacobian_rotation[:, dof_address]

        return error, jacobian

    @staticmethod
    def _rotation_vector(rotation):
        cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
        angle = np.arccos(cosine)
        skew = np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ]
        )
        if angle < 1e-6:
            return 0.5 * skew
        return (angle / (2.0 * np.sin(angle))) * skew

    @staticmethod
    def _parse_pose(pose):
        if not isinstance(pose, dict):
            raise TypeError("wrist pose must be a dictionary")
        try:
            position = np.asarray(pose["position"], dtype=float)
            rotation_value = pose["rotation"] if "rotation" in pose else pose["quaternion"]
            quaternion_xyzw = np.asarray(rotation_value, dtype=float)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "wrist pose must contain position and rotation/quaternion"
            ) from error
        if position.shape != (3,) or quaternion_xyzw.shape != (4,):
            raise ValueError("position must have 3 values and quaternion 4 values")
        norm = np.linalg.norm(quaternion_xyzw)
        if norm <= 1e-12:
            raise ValueError("wrist quaternion must not be zero")
        x, y, z, w = quaternion_xyzw / norm
        rotation = np.empty((3, 3))
        mujoco.mju_quat2Mat(rotation.reshape(-1), np.array([w, x, y, z]))
        return position, rotation

    @staticmethod
    def _validate_vector(values, name):
        if len(values) != G1_29_ArmIK.JOINT_COUNT:
            raise ValueError(f"{name} must contain 14 values")
        if not all(isinstance(value, (int, float)) for value in values):
            raise TypeError(f"{name} must contain only numbers")
        
        
    def ik_solver(self, left_target, right_target, current_joint_velocities):
        if left_target is None or right_target is None:
            raise ValueError("Both left and right targets must be provided")

        current_q = np.asarray(self.current_joint_positions, dtype=float)
        current_dq = np.asarray(current_joint_velocities, dtype=float)

        if current_q.shape != (self.JOINT_COUNT,):
            raise ValueError("Current joint positions must contain 14 values")

        if current_dq.shape != (self.JOINT_COUNT,):
            raise ValueError("Current joint velocities must contain 14 values")

        if not np.all(np.isfinite(current_q)):
            raise ValueError("Current joint positions contain invalid values")

        if not np.all(np.isfinite(current_dq)):
            raise ValueError("Current joint velocities contain invalid values")

        # Convert either a dictionary or a target object into
        # the dictionary format expected by _parse_pose().
        def prepare_target(target, name):
            if isinstance(target, dict):
                position = target.get("position")
                quaternion = target.get(
                    "quaternion",
                    target.get("rotation", target.get("orientation")),
                )
            else:
                position = getattr(target, "position", None)
                quaternion = getattr(
                    target,
                    "orientation",
                    getattr(target, "quaternion", None),
                )

            if position is None or quaternion is None:
                raise ValueError(
                    f"{name} must contain position and orientation"
                )

            return {
                "position": position,
                "quaternion": quaternion,
            }

        targets = (
            self._parse_pose(prepare_target(left_target, "Left target")),
            self._parse_pose(prepare_target(right_target, "Right target")),
        )

        # Start from the latest measured joint positions.
        q = current_q.copy()

        # Update MuJoCo with the starting configuration.
        self._set_arm_q(q)
        mujoco.mj_forward(self.model, self.data)

        # This solver calculates positions, not a velocity trajectory.
        joint_velocities = [0.0] * self.JOINT_COUNT

        for _ in range(self.max_iterations):
            error, jacobian = self._task_error_and_jacobian(targets)

            position_converged = (
                np.linalg.norm(error[0:3]) <= self.position_tolerance
                and np.linalg.norm(error[6:9]) <= self.position_tolerance
            )
            orientation_converged = (
                np.linalg.norm(error[3:6]) <= self.orientation_tolerance
                and np.linalg.norm(error[9:12]) <= self.orientation_tolerance
            )

            if position_converged and orientation_converged:
                return {
                    "new_positions": q.tolist(),
                    "joint_velocities": joint_velocities,
                    "success": True,
                }

            system = (
                jacobian @ jacobian.T
                + (self.damping**2) * np.eye(jacobian.shape[0])
            )

            try:
                delta_q = jacobian.T @ np.linalg.solve(system, error)
            except np.linalg.LinAlgError:
                break

            if not np.all(np.isfinite(delta_q)):
                break

            delta_q = np.clip(delta_q, -0.15, 0.15)
            q = self._clip_to_joint_limits(q + delta_q)

            # Update MuJoCo for the next iteration.
            self._set_arm_q(q)
            mujoco.mj_forward(self.model, self.data)

        # Check the result after the final correction as well.
        error, _ = self._task_error_and_jacobian(targets)

        position_converged = (
            np.linalg.norm(error[0:3]) <= self.position_tolerance
            and np.linalg.norm(error[6:9]) <= self.position_tolerance
        )
        orientation_converged = (
            np.linalg.norm(error[3:6]) <= self.orientation_tolerance
            and np.linalg.norm(error[9:12]) <= self.orientation_tolerance
        )

        if position_converged and orientation_converged:
            return {
                "new_positions": q.tolist(),
                "joint_velocities": joint_velocities,
                "success": True,
            }

        # Do not return an unsuccessful partial solution as a robot command.
        return {
            "new_positions": current_q.tolist(),
            "joint_velocities": joint_velocities,
            "success": False,
        }



def start_teleoperation(mode=0, run_demo=True):
    if mode == 0:
        ik = G1_29_ArmIK()
        viewer_thread = open_g1_mujoco_window()
        ik.current_joint_positions = viewer_thread.get_current_arm_joint_positions()

        if run_demo:
            demo_poses = (
                (
                    {
                        "position": [0.168082, 0.151458, 0.764061],
                        "quaternion": [-0.128704, 0.306852, 0.033876, 0.942406],
                    },
                    {
                        "position": [0.262896, -0.139070, 0.852973],
                        "quaternion": [0.109813, 0.050277, 0.013425, 0.992589],
                    },
                ),
#                (
#                    {
#                        "position": [0.241275, 0.151653, 0.888231],
#                        "quaternion": [0.0000293, 0.0000275, -0.0000958, 1.0],
#                    },
#                    {
#                        "position": [0.241275, -0.151643, 0.888231],
#                        "quaternion": [-0.0000293, 0.0000275, 0.0000958, 1.0],
#                    },
#                ),
            )

            for index, (left_pose, right_pose) in enumerate(demo_poses):
                if index:
                    time.sleep(8.0)
                    ik.current_joint_positions = (
                        viewer_thread.get_current_arm_joint_positions()
                    )

                solution = ik.ik_solver(left_pose, right_pose, [0.0] * 14)
                if not solution["success"]:
                    raise RuntimeError("IK did not converge for the demo wrist poses")

                viewer_thread.set_arm_joint_positions(
                    solution["new_positions"],
                    solution["joint_velocities"],
                    duration=3.0,
                )

        return ik, viewer_thread
    elif mode == 1:
        arm_controller = initialize_arm_controller()
        arm_controller.start()
        arm_controller.set_arm_velocity_limit(0.5)
        arm_controller.set_arm_torque_limit(0.5)
        arm_controller.ctrl_dual_arm_go_home()

    raise ValueError(f"Unsupported teleoperation mode: {mode}")