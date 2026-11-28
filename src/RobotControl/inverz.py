import time
from pathlib import Path
from threading import Lock, Thread
from typing import Iterable, Sequence
import mujoco
import mujoco.viewer
import numpy as np

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
    MotionSwitcherClient,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

def start_teleoperation(mode=0):
    if mode == 0:
        ik = G1_29_ArmIK()
        left_wrist_pose = {
            "position": [0.168082, 0.151458, 0.764061],
            "quaternion": [-0.128704, 0.306852, 0.033876, 0.942406],
        }

        right_wrist_pose = {
            "position": [0.262896, -0.139070, 0.852973],
            "quaternion": [0.109813, 0.050277, 0.013425, 0.992589],
        }

        current_q = [0.0] * 14
        current_dq = [0.0] * 14
        joint_angles, joint_velocities = ik.solve_ik(
            left_wrist_pose,
            right_wrist_pose,
            current_q,
            current_dq,
        )
        viewer_thread = open_g1_mujoco_window()
        time.sleep(5.0)  # Allow the viewer to initialize
        viewer_thread.set_arm_joint_positions(
            joint_angles,
            joint_velocities,
            duration=5.0,
        )
        time.sleep(10.0)  # Allow time for the transition to complete
        viewer_thread.set_arm_joint_positions(
            [0.0] * 14,
            [0.0] * 14,
            duration=5.0,
        )
    elif mode == 1:
        initialize_arm_controller()


def initialize_arm_controller(network_interface=None, simulation_mode=False):
    """Initialize DDS, release the active motion mode, and create the arm controller."""
    if network_interface is None:
        ChannelFactoryInitialize(0)
    else:
        ChannelFactoryInitialize(0, networkInterface=network_interface)

    motion_switcher = MotionSwitcher()
    status, _ = motion_switcher.Enter_Debug_Mode()

    if status != 0:
        raise RuntimeError("Failed to enter debug mode")

    return G1_29_ArmController(
        motion_mode=False,
        simulation_mode=simulation_mode,
    )

def calculate_inverse_kinematics(current_position, target_position):
    """
    Calculate the inverse kinematics to move from the current position to the target position.

    Parameters:
    current_position (tuple): The current position of the robot arm (x, y, z).
    target_position (tuple): The desired target position of the robot arm (x, y, z).

    Returns:
    tuple: The joint angles required to reach the target position.
    """
    # Placeholder for inverse kinematics calculation
    # This would typically involve solving equations based on the robot's geometry
    joint_angles = (0.0, 0.0, 0.0)  # Replace with actual calculations

    return joint_angles


class MotionSwitcher:
    """Small local wrapper around the Unitree motion-switcher client."""

    def __init__(self):
        self._client = MotionSwitcherClient()
        self._client.SetTimeout(5.0)
        self._client.Init()

    def Enter_Debug_Mode(self):
        status, mode = self._client.CheckMode()
        if status != 0:
            return status, mode

        while mode and mode.get("name"):
            status, _ = self._client.ReleaseMode()
            if status != 0:
                return status, None
            time.sleep(0.1)
            status, mode = self._client.CheckMode()
            if status != 0:
                return status, mode

        return 0, mode


class G1_29_ArmController:
    """Publish arm commands and expose the latest 29-DOF arm state."""

    ARM_JOINTS = tuple(range(15, 22)) + tuple(range(22, 29))
    ENABLE_JOINT = 29

    def __init__(self, motion_mode=False, simulation_mode=False):
        self.motion_mode = motion_mode
        self.simulation_mode = simulation_mode
        self._lock = Lock()
        self._current_q = [0.0] * len(self.ARM_JOINTS)
        self._current_dq = [0.0] * len(self.ARM_JOINTS)
        self._publisher = None
        self._crc = None

        if not simulation_mode:
            self._publisher = ChannelPublisher("rt/arm_sdk", LowCmd_)
            self._publisher.Init()
            subscriber = ChannelSubscriber("rt/lowstate", LowState_)
            subscriber.Init(self._low_state_handler, 10)
            self._crc = CRC()

    def _low_state_handler(self, message):
        with self._lock:
            self._current_q = [
                message.motor_state[index].q for index in self.ARM_JOINTS
            ]
            self._current_dq = [
                message.motor_state[index].dq for index in self.ARM_JOINTS
            ]

    def get_current_dual_arm_q(self):
        with self._lock:
            return list(self._current_q)

    def get_current_dual_arm_dq(self):
        with self._lock:
            return list(self._current_dq)

    def ctrl_dual_arm(self, joint_positions, feedforward_torques):
        positions = self._validated_vector(joint_positions, "joint_positions")
        torques = self._validated_vector(feedforward_torques, "feedforward_torques")

        if self.simulation_mode:
            with self._lock:
                self._current_q = positions
            return

        if self._publisher is None or self._crc is None:
            raise RuntimeError("Arm controller is not initialized")

        command = unitree_hg_msg_dds__LowCmd_()
        command.motor_cmd[self.ENABLE_JOINT].q = 1.0
        for index, joint in enumerate(self.ARM_JOINTS):
            motor = command.motor_cmd[joint]
            motor.q = positions[index]
            motor.dq = 0.0
            motor.kp = 40.0
            motor.kd = 1.0
            motor.tau = torques[index]
        command.crc = self._crc.Crc(command)
        self._publisher.Write(command)

    def ctrl_dual_arm_go_home(self):
        self.ctrl_dual_arm([0.0] * len(self.ARM_JOINTS), [0.0] * len(self.ARM_JOINTS))

    @staticmethod
    def _validated_vector(values: Iterable[float], name: str):
        vector = list(values)
        if len(vector) != 14:
            raise ValueError(f"{name} must contain 14 values")
        if not all(isinstance(value, (int, float)) for value in vector):
            raise TypeError(f"{name} must contain only numbers")
        return [float(value) for value in vector]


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
                Path(__file__).resolve().parents[1]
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

    def solve_ik(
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
        "left_hip_pitch_joint" ,
        "left_hip_roll_joint" ,
        "left_hip_yaw_joint" ,
        "left_knee_joint" ,
        "left_ankle_pitch_joint" ,
        "left_ankle_roll_joint" ,
        "right_hip_pitch_joint" ,
        "right_hip_roll_joint" ,
        "right_hip_yaw_joint" ,
        "right_knee_joint" ,
        "right_ankle_pitch_joint" ,
        "right_ankle_roll_joint" ,
        "waist_yaw_joint" ,
        "waist_roll_joint" ,
        "waist_pitch_joint" ,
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
            self.current_joint_angles[joint_name] = self.data.qpos[self.model.jnt_qposadr[joint_id]]
            print(f"Set joint '{joint_name}' to angle {angle:.4f} radians. Current angle: {self.current_joint_angles[joint_name]:.4f} radians.")
        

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
                    self._update_arm_transition_locked()
                    self._reset_floating_base_locked()
                    mujoco.mj_step(self.model, self.data)
                    self._reset_floating_base_locked()
                    with viewer.lock():
                        viewer.sync()
                time.sleep(
                    max(
                        0.0,
                        self.model.opt.timestep
                        - (time.perf_counter() - start_time),
                    )
                )


def open_g1_mujoco_window(model_path=None, ground=True):
    """Open the G1 29-DOF model in a MuJoCo viewer thread."""
    if model_path is None:
        model_path = (
            Path(__file__).resolve().parents[1]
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