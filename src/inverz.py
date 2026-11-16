import time
from threading import Lock
from typing import Iterable, Sequence

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
    MotionSwitcherClient,
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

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