import time
from pathlib import Path
from threading import Lock, Thread
from typing import Iterable, Sequence
import mujoco
import mujoco.viewer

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
        viewer_thread = open_g1_mujoco_window()
        viewer_thread.set_arm_joint_positions([0.3] * 14)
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
    """Project-owned IK interface with a safe, state-preserving default solver."""

    JOINT_COUNT = 14

    def solve_ik(
        self,
        left_wrist_pose,
        right_wrist_pose,
        current_q: Sequence[float],
        current_dq: Sequence[float],
    ):
        del left_wrist_pose, right_wrist_pose
        if len(current_q) != self.JOINT_COUNT:
            raise ValueError("current_q must contain 14 values")
        if len(current_dq) != self.JOINT_COUNT:
            raise ValueError("current_dq must contain 14 values")
        if not all(isinstance(value, (int, float)) for value in current_q):
            raise TypeError("current_q must contain only numbers")
        if not all(isinstance(value, (int, float)) for value in current_dq):
            raise TypeError("current_dq must contain only numbers")

        # Keep the robot stationary until the application supplies its IK model.
        return list(current_q), [0.0] * self.JOINT_COUNT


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

    def __init__(self, model, data):
        super().__init__(name="g1-mujoco-viewer", daemon=True)
        self.model = model
        self.data = data
        self._data_lock = Lock()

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

    def set_arm_joint_positions(self, joint_positions):
        """Set all 14 arm joint positions in radians using Unitree arm order."""
        positions = list(joint_positions)
        if len(positions) != len(self.ARM_JOINT_NAMES):
            raise ValueError("joint_positions must contain 14 values")
        if not all(isinstance(value, (int, float)) for value in positions):
            raise TypeError("joint_positions must contain only numbers")

        with self._data_lock:
            for joint_name, angle in zip(self.ARM_JOINT_NAMES, positions):
                joint_id = mujoco.mj_name2id(
                    self.model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    joint_name,
                )
                if joint_id < 0:
                    raise ValueError(f"Unknown MuJoCo joint: {joint_name}")
                self._set_joint_angle_locked(joint_id, angle)
            mujoco.mj_forward(self.model, self.data)

    def _set_joint_angle_locked(self, joint_id, angle):
        if self.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Joint is not a hinge joint: {joint_id}")
        self.data.qpos[self.model.jnt_qposadr[joint_id]] = float(angle)

    def run(self):
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            while viewer.is_running():
                start_time = time.perf_counter()
                with self._data_lock:
                    mujoco.mj_step(self.model, self.data)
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