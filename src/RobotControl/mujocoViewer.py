import time
from pathlib import Path
from threading import Lock, Thread
from typing import Sequence

import mujoco
import mujoco.viewer
import numpy as np


class MujocoViewerThread(Thread):
    """Thread running a MuJoCo viewer with thread-safe joint commands."""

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

    LOCKED_JOINTS = (
        "left_hip_pitch_joint",
        "left_hip_roll_joint",
        "left_hip_yaw_joint",
        "left_knee_joint",
        "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint",
        "right_hip_roll_joint",
        "right_hip_yaw_joint",
        "right_knee_joint",
        "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
    )

    current_joint_angles = dict.fromkeys(ARM_JOINT_NAMES, 0.0)

    def __init__(self, model, data):
        super().__init__(name="g1-mujoco-viewer", daemon=True)
        self.model = model
        self.data = data
        self._data_lock = Lock()
        self._transition_start = None
        self._transition_duration = 0.0
        self._transition_start_positions = None
        self._transition_target_positions = None

        self._floating_joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "floating_base_joint",
        )
        if self._floating_joint_id >= 0:
            qpos_address = self.model.jnt_qposadr[self._floating_joint_id]
            dof_address = self.model.jnt_dofadr[self._floating_joint_id]
            self._floating_qpos = self.data.qpos[qpos_address:qpos_address + 7].copy()
            self._floating_dof_address = dof_address
            self._floating_qpos_address = qpos_address

        with self._data_lock:
            for joint_name in self.LOCKED_JOINTS:
                joint_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_name,
                )
                if joint_id < 0:
                    raise ValueError(f"Unknown MuJoCo joint: {joint_name}")
                self._set_joint_angle_locked(joint_id, 0.0)

    def set_joint_angle(self, joint_name, angle):
        """Set a hinge joint angle in radians."""
        joint_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_JOINT,
            joint_name,
        )
        if joint_id < 0:
            raise ValueError(f"Unknown MuJoCo joint: {joint_name}")
        if self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Joint is not a hinge joint: {joint_name}")

        with self._data_lock:
            self._set_joint_angle_locked(joint_id, angle)
            mujoco.mj_forward(self.model, self.data)
            self.current_joint_angles[joint_name] = self.data.qpos[
                self.model.jnt_qposadr[joint_id]
            ]

    def set_arm_joint_positions(
        self,
        joint_positions,
        joint_velocities=None,
        duration=5.0,
    ):
        """Set arm positions and optional joint velocities in Unitree arm order."""
        positions = list(joint_positions)
        if len(positions) != len(self.ARM_JOINT_NAMES):
            raise ValueError("joint_positions must contain 14 values")
        if not all(isinstance(value, (int, float)) for value in positions):
            raise TypeError("joint_positions must contain only numbers")
        if not isinstance(duration, (int, float)) or duration <= 0.0:
            raise ValueError("duration must be a positive number")

        if joint_velocities is None:
            velocities = [0.0] * len(self.ARM_JOINT_NAMES)
        else:
            velocities = list(joint_velocities)
            if len(velocities) != len(self.ARM_JOINT_NAMES):
                raise ValueError("joint_velocities must contain 14 values")
            if not all(isinstance(value, (int, float)) for value in velocities):
                raise TypeError("joint_velocities must contain only numbers")

        with self._data_lock:
            start_positions = []
            for joint_name in self.ARM_JOINT_NAMES:
                joint_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_name,
                )
                if joint_id < 0:
                    raise ValueError(f"Unknown MuJoCo joint: {joint_name}")
                start_positions.append(
                    self.data.qpos[self.model.jnt_qposadr[joint_id]]
                )

            self._transition_start = time.perf_counter()
            self._transition_duration = float(duration)
            self._transition_start_positions = start_positions
            self._transition_target_positions = [float(value) for value in positions]
            mujoco.mj_forward(self.model, self.data)

            for joint_name, velocity in zip(
                self.ARM_JOINT_NAMES,
                velocities,
            ):
                joint_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_name,
                )
                self.data.qvel[self.model.jnt_dofadr[joint_id]] = float(velocity)

    def _update_arm_transition_locked(self):
        if self._transition_start is None:
            return

        elapsed = time.perf_counter() - self._transition_start
        progress = min(elapsed / self._transition_duration, 1.0)
        smooth_progress = progress * progress * (3.0 - 2.0 * progress)

        for index, joint_name in enumerate(self.ARM_JOINT_NAMES):
            joint_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name,
            )
            start = self._transition_start_positions[index]
            target = self._transition_target_positions[index]
            angle = start + (target - start) * smooth_progress
            self._set_joint_angle_locked(joint_id, angle)
            self.current_joint_angles[joint_name] = angle

            if progress < 1.0:
                smooth_velocity = 6.0 * progress * (1.0 - progress)
                velocity = (target - start) / self._transition_duration
                velocity *= smooth_velocity
            else:
                velocity = 0.0
            self.data.qvel[self.model.jnt_dofadr[joint_id]] = float(velocity)

        mujoco.mj_forward(self.model, self.data)

    def _set_joint_angle_locked(self, joint_id, angle):
        if self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Joint is not a hinge joint: {joint_id}")
        self.data.qpos[self.model.jnt_qposadr[joint_id]] = float(angle)

    def _reset_floating_base_locked(self):
        if self._floating_joint_id < 0:
            return
        self.data.qpos[
            self._floating_qpos_address:self._floating_qpos_address + 7
        ] = self._floating_qpos
        self.data.qvel[
            self._floating_dof_address:self._floating_dof_address + 6
        ] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def run(self):
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running():
                start_time = time.perf_counter()

                with self._data_lock:
                    # Update arm joint positions.
                    self._update_arm_transition_locked()

                    # Keep the floating base fixed.
                    self._reset_floating_base_locked()

                    # Recalculate the complete kinematic state.
                    mujoco.mj_forward(self.model, self.data)

                    with viewer.lock():
                        viewer.sync()

                time.sleep(
                    max(
                        0.0,
                        self.model.opt.timestep - (time.perf_counter() - start_time)
                    )
                )
                
    def get_current_arm_joint_positions(self):
        """Get the current arm joint positions in Unitree arm order."""
        with self._data_lock:
            return [
                self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_name,
                )]]
                for joint_name in self.ARM_JOINT_NAMES
            ]

    def get_body_pose(self, body_name):
        """Get a body's world position and rotation matrix."""
        body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            body_name,
        )
        if body_id < 0:
            raise ValueError(f"Unknown MuJoCo body: {body_name}")

        with self._data_lock:
            mujoco.mj_forward(self.model, self.data)
            return (
                self.data.xpos[body_id].copy(),
                self.data.xmat[body_id].reshape(3, 3).copy(),
            )

def open_g1_mujoco_window(model_path=None, ground=True):
    """Open the G1 29-DOF model in a MuJoCo viewer thread."""
    if model_path is None:
        model_path = (
            Path(__file__).resolve().parents[2]
            / "models"
            / "unitree_robots"
            / "g1"
            / "g1_29dof.xml"
        )
    else:
        model_path = Path(model_path).expanduser().resolve()

    if not model_path.is_file():
        raise FileNotFoundError(f"MuJoCo model not found: {model_path}")

    spec = mujoco.MjSpec.from_file(str(model_path))
    if ground:
        ground_geom = spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[10.0, 10.0, 0.1],
            pos=[0.0, 0.0, 0.0],
        )
        ground_geom.rgba = [0.35, 0.35, 0.35, 1.0]

    spec.option.gravity = [0.0, 0.0, 0.0]
    model = spec.compile()
    data = mujoco.MjData(model)
    viewer_thread = MujocoViewerThread(model, data)
    viewer_thread.start()
    return viewer_thread
