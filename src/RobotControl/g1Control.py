import numpy as np
import threading
import time
from enum import IntEnum

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize # dds
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import ( LowCmd_  as hg_LowCmd, LowState_ as hg_LowState) # idl for g1, h1_2
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.utils.crc import CRC

from unitree_sdk2py.idl.unitree_go.msg.dds_ import ( LowCmd_  as go_LowCmd, LowState_ as go_LowState)  # idl for h1
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_

from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
    MotionSwitcherClient,
)

import logging_mp
logger_mp = logging_mp.getLogger(__name__)

kTopicLowCommand_Debug  = "rt/lowcmd"
kTopicLowCommand_Motion = "rt/arm_sdk"
kTopicLowState = "rt/lowstate"

G1_29_Num_Motors = 35

def wait_for_dds(is_ready, controller_name, timeout=5.0, poll_interval=0.1):
    logger_mp.warning(f"[{controller_name}] Waiting to subscribe dds...")
    deadline = time.monotonic() + timeout
    while not is_ready():
        if time.monotonic() >= deadline:
            error_msg = f"[{controller_name}] Failed to subscribe dds within {timeout:.1f} seconds."
            logger_mp.error(error_msg)
            raise TimeoutError(error_msg)
        time.sleep(poll_interval)
    logger_mp.info(f"[{controller_name}] Subscribe dds ok.")

class MotorState:
    def __init__(self):
        self.q = None
        self.dq = None

class G1_29_LowState:
    def __init__(self):
        self.motor_state = [MotorState() for _ in range(G1_29_Num_Motors)]
        
class DataBuffer:
    def __init__(self):
        self.data = None
        self.lock = threading.Lock()

    def GetData(self):
        with self.lock:
            return self.data

    def SetData(self, data):
        with self.lock:
            self.data = data


class G1_29_ArmController:
    def __init__(self, motion_mode = False, simulation_mode = False):
        logger_mp.info("Initialize G1_29_ArmController...")
        self.q_target = np.zeros(14)
        self.tauff_target = np.zeros(14)
        self.motion_mode = motion_mode
        self.simulation_mode = simulation_mode
        self.kp_high = 300.0
        self.kd_high = 3.0
        self.kp_low = 80.0
        self.kd_low = 3.0
        self.kp_wrist = 40.0
        self.kd_wrist = 1.5

        self.all_motor_q = None
        self.set_arm_velocity_limit()
        self.control_dt = 1.0 / 250.0

        if self.motion_mode:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Motion, hg_LowCmd)
        else:
            self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()
        self.mode_machine = None
        self.lowstate_sub_ready = False

        # initialize subscribe thread
        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        wait_for_dds(lambda: self.lowstate_sub_ready, "G1_29_ArmController")

        # initialize hg's lowcmd msg
        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()

        self.all_motor_q = self.get_current_motor_q()
        logger_mp.debug(f"Current all body motor state q:\n{self.all_motor_q} \n")
        logger_mp.debug(f"Current two arms motor state q:\n{self.get_current_dual_arm_q()}\n")
        logger_mp.info("Lock all joints except two arms...")

        arm_indices = set(member.value for member in G1_29_JointArmIndex)
        for id in G1_29_JointIndex:
            self.msg.motor_cmd[id].mode = 1
            if id.value in arm_indices:
                if self._Is_wrist_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_wrist
                    self.msg.motor_cmd[id].kd = self.kd_wrist
                else:
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
            else:
                if self._Is_weak_motor(id):
                    self.msg.motor_cmd[id].kp = self.kp_low
                    self.msg.motor_cmd[id].kd = self.kd_low
                else:
                    self.msg.motor_cmd[id].kp = self.kp_high
                    self.msg.motor_cmd[id].kd = self.kd_high
            self.msg.motor_cmd[id].q  = self.all_motor_q[id]
        logger_mp.info("Lock OK!")

        # initialize publish thread
        self.publish_thread = threading.Thread(target=self._ctrl_motor_state)
        self.ctrl_lock = threading.Lock()
        self.publish_thread.daemon = True
        self.publish_thread.start()

        logger_mp.info("Initialize G1_29_ArmController OK!")

    def _subscribe_motor_state(self):
        while True:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                lowstate = G1_29_LowState()
                for id in range(G1_29_Num_Motors):
                    lowstate.motor_state[id].q  = msg.motor_state[id].q
                    lowstate.motor_state[id].dq = msg.motor_state[id].dq
                self.lowstate_buffer.SetData(lowstate)
                self.mode_machine = msg.mode_machine
                self.lowstate_sub_ready = True
            time.sleep(0.002)

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_dual_arm_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        cliped_arm_q_target = current_q + delta / max(motion_scale, 1.0)
        return cliped_arm_q_target

    def _ctrl_motor_state(self):
        if self.motion_mode:
            self.msg.motor_cmd[G1_29_JointIndex.kNotUsedJoint0].q = 1.0;

        while True:
            start_time = time.time()

            with self.ctrl_lock:
                arm_q_target     = self.q_target
                arm_tauff_target = self.tauff_target

            if self.simulation_mode:
                cliped_arm_q_target = arm_q_target
            else:
                cliped_arm_q_target = self.clip_arm_q_target(arm_q_target, velocity_limit = self.arm_velocity_limit)

            for idx, id in enumerate(G1_29_JointArmIndex):
                self.msg.motor_cmd[id].q = cliped_arm_q_target[idx]
                self.msg.motor_cmd[id].dq = 0
                self.msg.motor_cmd[id].tau = arm_tauff_target[idx]   

            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)

            current_time = time.time()
            all_t_elapsed = current_time - start_time
            sleep_time = max(0, (self.control_dt - all_t_elapsed))
            time.sleep(sleep_time)

    def ctrl_dual_arm(self, q_target, tauff_target):
        '''Set control target values q & tau of the left and right arm motors.'''
        with self.ctrl_lock:
            self.q_target = q_target
            self.tauff_target = tauff_target

    def get_mode_machine(self):
        '''Return current dds mode machine.'''
        if self.mode_machine is None:
            raise RuntimeError("G1 low state is not ready.")
        return self.mode_machine
    
    def get_current_motor_q(self):
        '''Return current state q of all body motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_29_JointIndex])
    
    def get_current_dual_arm_q(self):
        '''Return current state q of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].q for id in G1_29_JointArmIndex])
    
    def get_current_dual_arm_dq(self):
        '''Return current state dq of the left and right arm motors.'''
        return np.array([self.lowstate_buffer.GetData().motor_state[id].dq for id in G1_29_JointArmIndex])
    
    def ctrl_dual_arm_go_home(self):
        '''Move both the left and right arms of the robot to their home position by setting the target joint angles (q) and torques (tau) to zero.'''
        logger_mp.info("[G1_29_ArmController] ctrl_dual_arm_go_home start...")
        max_attempts = 100
        current_attempts = 0
        with self.ctrl_lock:
            self.q_target = np.zeros(14)
        tolerance = 0.05  # Tolerance threshold for joint angles to determine "close to zero", can be adjusted based on your motor's precision requirements
        while current_attempts < max_attempts:
            current_q = self.get_current_dual_arm_q()
            if np.all(np.abs(current_q) < tolerance):
                if self.motion_mode:
                    for weight in np.linspace(1, 0, num=101):
                        self.msg.motor_cmd[G1_29_JointIndex.kNotUsedJoint0].q = weight;
                        time.sleep(0.02)
                logger_mp.info("[G1_29_ArmController] both arms have reached the home position.")
                break
            current_attempts += 1
            time.sleep(0.05)

    def set_arm_velocity_limit(self, velocity_limit = 30.0):
        '''Set the arm joint velocity limit in radians per second.'''
        velocity_limit = float(velocity_limit)
        if not np.isfinite(velocity_limit) or velocity_limit <= 0.0:
            raise ValueError("arm_velocity_limit must be a positive finite value.")
        self.arm_velocity_limit = velocity_limit

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            G1_29_JointIndex.kLeftAnklePitch.value,
            G1_29_JointIndex.kRightAnklePitch.value,
            # Left arm
            G1_29_JointIndex.kLeftShoulderPitch.value,
            G1_29_JointIndex.kLeftShoulderRoll.value,
            G1_29_JointIndex.kLeftShoulderYaw.value,
            G1_29_JointIndex.kLeftElbow.value,
            # Right arm
            G1_29_JointIndex.kRightShoulderPitch.value,
            G1_29_JointIndex.kRightShoulderRoll.value,
            G1_29_JointIndex.kRightShoulderYaw.value,
            G1_29_JointIndex.kRightElbow.value,
        ]
        return motor_index.value in weak_motors
    
    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            G1_29_JointIndex.kLeftWristRoll.value,
            G1_29_JointIndex.kLeftWristPitch.value,
            G1_29_JointIndex.kLeftWristyaw.value,
            G1_29_JointIndex.kRightWristRoll.value,
            G1_29_JointIndex.kRightWristPitch.value,
            G1_29_JointIndex.kRightWristYaw.value,
        ]
        return motor_index.value in wrist_motors

class G1_29_JointArmIndex(IntEnum):
    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28

class G1_29_JointIndex(IntEnum):
    # Left leg
    kLeftHipPitch = 0
    kLeftHipRoll = 1
    kLeftHipYaw = 2
    kLeftKnee = 3
    kLeftAnklePitch = 4
    kLeftAnkleRoll = 5

    # Right leg
    kRightHipPitch = 6
    kRightHipRoll = 7
    kRightHipYaw = 8
    kRightKnee = 9
    kRightAnklePitch = 10
    kRightAnkleRoll = 11

    kWaistYaw = 12
    kWaistRoll = 13
    kWaistPitch = 14

    # Left arm
    kLeftShoulderPitch = 15
    kLeftShoulderRoll = 16
    kLeftShoulderYaw = 17
    kLeftElbow = 18
    kLeftWristRoll = 19
    kLeftWristPitch = 20
    kLeftWristyaw = 21

    # Right arm
    kRightShoulderPitch = 22
    kRightShoulderRoll = 23
    kRightShoulderYaw = 24
    kRightElbow = 25
    kRightWristRoll = 26
    kRightWristPitch = 27
    kRightWristYaw = 28
    
    # not used
    kNotUsedJoint0 = 29
    kNotUsedJoint1 = 30
    kNotUsedJoint2 = 31
    kNotUsedJoint3 = 32
    kNotUsedJoint4 = 33
    kNotUsedJoint5 = 34

class G1_29_Internal_Dex1_JointIndex(IntEnum):
    kLeftDex1_1 = 31
    kRightDex1_1 = 33

class G1_29_Arm_Internal_Dex1_Controller:
    BODY_MOTOR_COUNT = 29
    DELTA_GRIPPER_CMD = 0.18
    THUMB_INDEX_DISTANCE = (5.0, 7.0)
    MAPPED_GRIPPER_RANGE = (0.0, 5.4)

    def __init__(self, left_gripper_value_in, right_gripper_value_in,
                 dual_gripper_data_lock = None, dual_gripper_state_out = None,
                 dual_gripper_action_out = None, simulation_mode = False,
                 xr_motion_data_ready_in = None, motion_mode = False):
        logger_mp.info("Initialize G1_29_Arm_Internal_Dex1_Controller...")

        if motion_mode:
            raise ValueError("Internal Dex1 does not currently support motion mode.")

        self.left_gripper_value_in = left_gripper_value_in
        self.right_gripper_value_in = right_gripper_value_in
        self.dual_gripper_data_lock = dual_gripper_data_lock
        self.dual_gripper_state_out = dual_gripper_state_out
        self.dual_gripper_action_out = dual_gripper_action_out
        self.xr_motion_data_ready_in = xr_motion_data_ready_in

        self.left_gripper_index = G1_29_Internal_Dex1_JointIndex.kLeftDex1_1.value
        self.right_gripper_index = G1_29_Internal_Dex1_JointIndex.kRightDex1_1.value
        self.gripper_kp = 5.0
        self.gripper_kd = 0.05

        self.q_target = np.zeros(14)
        self.tauff_target = np.zeros(14)
        self.gripper_q_target = np.zeros(2)
        self.motion_mode = motion_mode
        self.simulation_mode = simulation_mode

        self.kp_high = 300.0
        self.kd_high = 3.0
        self.kp_low = 80.0
        self.kd_low = 3.0
        self.kp_wrist = 40.0
        self.kd_wrist = 1.5

        self.all_motor_q = None
        self.set_arm_velocity_limit()
        self.control_dt = 1.0 / 250.0
        self.running = True
        self.ctrl_lock = threading.Lock()

        if simulation_mode:
            self.gripper_smooth_filter = None
        else:
            from weighted_moving_filter import WeightedMovingFilter
            self.gripper_smooth_filter = WeightedMovingFilter(np.array([0.5, 0.3, 0.2]), 2)

        self.lowcmd_publisher = ChannelPublisher(kTopicLowCommand_Debug, hg_LowCmd)
        self.lowcmd_publisher.Init()
        self.lowstate_subscriber = ChannelSubscriber(kTopicLowState, hg_LowState)
        self.lowstate_subscriber.Init()
        self.lowstate_buffer = DataBuffer()
        self.mode_machine = None
        self.lowstate_sub_ready = False

        self.subscribe_thread = threading.Thread(target=self._subscribe_motor_state)
        self.subscribe_thread.daemon = True
        self.subscribe_thread.start()

        wait_for_dds(lambda: self.lowstate_sub_ready, "G1_29_Arm_Internal_Dex1_Controller")

        self.crc = CRC()
        self.msg = unitree_hg_msg_dds__LowCmd_()
        self.msg.mode_pr = 0
        self.msg.mode_machine = self.get_mode_machine()
        self.all_motor_q = self.get_current_motor_q()

        self._configure_motor_commands()

        self.publish_thread = threading.Thread(target=self._ctrl_motor_state)
        self.publish_thread.daemon = True
        self.publish_thread.start()

        logger_mp.info("Initialize G1_29_Arm_Internal_Dex1_Controller OK!")

    def _ctrl_motor_state(self):
        while self.running:
            start_time = time.time()

            with self.ctrl_lock:
                arm_q_target = self.q_target
                arm_tauff_target = self.tauff_target

            if self.simulation_mode:
                cliped_arm_q_target = arm_q_target
            else:
                cliped_arm_q_target = self.clip_arm_q_target(
                    arm_q_target,
                    velocity_limit=self.arm_velocity_limit,
                )

            for idx, id in enumerate(G1_29_JointArmIndex):
                self.msg.motor_cmd[id].q = cliped_arm_q_target[idx]
                self.msg.motor_cmd[id].dq = 0
                self.msg.motor_cmd[id].tau = arm_tauff_target[idx]

            self._update_internal_dex1_motor_commands()

            self.msg.crc = self.crc.Crc(self.msg)
            self.lowcmd_publisher.Write(self.msg)

            sleep_time = max(0, self.control_dt - (time.time() - start_time))
            time.sleep(sleep_time)

    def _subscribe_motor_state(self):
        while self.running:
            msg = self.lowstate_subscriber.Read()
            if msg is not None:
                lowstate = G1_29_LowState()
                for id in range(G1_29_Num_Motors):
                    lowstate.motor_state[id].q = msg.motor_state[id].q
                    lowstate.motor_state[id].dq = msg.motor_state[id].dq
                self.lowstate_buffer.SetData(lowstate)
                self.mode_machine = msg.mode_machine
                self.lowstate_sub_ready = True
            time.sleep(0.002)

    def _configure_motor_commands(self):
        self.gripper_q_target = self.get_current_dual_gripper_q()
        arm_indices = {member.value for member in G1_29_JointArmIndex}
        gripper_indices = {self.left_gripper_index, self.right_gripper_index}

        for id in G1_29_JointIndex:
            cmd = self.msg.motor_cmd[id]
            cmd.q = self.all_motor_q[id]
            cmd.dq = 0.0
            cmd.tau = 0.0
            if id.value in gripper_indices:
                cmd.mode = 1
                cmd.kp = self.gripper_kp
                cmd.kd = self.gripper_kd
            elif id.value >= self.BODY_MOTOR_COUNT:
                cmd.mode = 0
                cmd.kp = 0.0
                cmd.kd = 0.0
            elif id.value in arm_indices:
                cmd.mode = 1
                if self._Is_wrist_motor(id):
                    cmd.kp = self.kp_wrist
                    cmd.kd = self.kd_wrist
                else:
                    cmd.kp = self.kp_low
                    cmd.kd = self.kd_low
            else:
                cmd.mode = 1
                if self._Is_weak_motor(id):
                    cmd.kp = self.kp_low
                    cmd.kd = self.kd_low
                else:
                    cmd.kp = self.kp_high
                    cmd.kd = self.kd_high

        logger_mp.debug(f"Current all body motor state q:\n{self.all_motor_q}\n")
        logger_mp.debug(f"Current two arms motor state q:\n{self.get_current_dual_arm_q()}\n")
        logger_mp.info(f"Current internal Dex1 q: {self.gripper_q_target}")

    def _update_internal_dex1_motor_commands(self):
        with self.left_gripper_value_in.get_lock():
            left_gripper_value = self.left_gripper_value_in.value
        with self.right_gripper_value_in.get_lock():
            right_gripper_value = self.right_gripper_value_in.value

        if self.xr_motion_data_ready_in is None:
            xr_motion_data_ready = True
        else:
            with self.xr_motion_data_ready_in.get_lock():
                xr_motion_data_ready = self.xr_motion_data_ready_in.value

        gripper_state = self.get_current_dual_gripper_q()
        if xr_motion_data_ready:
            gripper_q_target = np.array([
                np.interp(left_gripper_value, self.THUMB_INDEX_DISTANCE, self.MAPPED_GRIPPER_RANGE),
                np.interp(right_gripper_value, self.THUMB_INDEX_DISTANCE, self.MAPPED_GRIPPER_RANGE),
            ])
        else:
            gripper_q_target = gripper_state.copy()

        with self.ctrl_lock:
            self.gripper_q_target = gripper_q_target

        if self.simulation_mode:
            gripper_q_cmd = gripper_q_target
        else:
            gripper_q_cmd = np.clip(
                gripper_q_target,
                gripper_state - self.DELTA_GRIPPER_CMD,
                gripper_state + self.DELTA_GRIPPER_CMD,
            )

        if self.gripper_smooth_filter is not None:
            self.gripper_smooth_filter.add_data(gripper_q_cmd)
            gripper_q_cmd = self.gripper_smooth_filter.filtered_data

        for idx, id in enumerate((self.left_gripper_index, self.right_gripper_index)):
            cmd = self.msg.motor_cmd[id]
            cmd.mode = 1
            cmd.q = gripper_q_cmd[idx]
            cmd.dq = 0.0
            cmd.tau = 0.0
            cmd.kp = self.gripper_kp
            cmd.kd = self.gripper_kd

        if self.dual_gripper_state_out is not None and self.dual_gripper_action_out is not None:
            if self.dual_gripper_data_lock is None:
                self._write_gripper_output(gripper_state, gripper_q_cmd)
            else:
                with self.dual_gripper_data_lock:
                    self._write_gripper_output(gripper_state, gripper_q_cmd)

    def _write_gripper_output(self, state, action):
        self.dual_gripper_state_out[:] = state
        self.dual_gripper_action_out[:] = action

    def get_current_dual_gripper_q(self):
        lowstate = self.lowstate_buffer.GetData()
        return np.array([
            lowstate.motor_state[self.left_gripper_index].q,
            lowstate.motor_state[self.right_gripper_index].q,
        ])

    def clip_arm_q_target(self, target_q, velocity_limit):
        current_q = self.get_current_dual_arm_q()
        delta = target_q - current_q
        motion_scale = np.max(np.abs(delta)) / (velocity_limit * self.control_dt)
        return current_q + delta / max(motion_scale, 1.0)

    def ctrl_dual_arm(self, q_target, tauff_target):
        """Set target position and feed-forward torque for both arms."""
        with self.ctrl_lock:
            self.q_target = q_target
            self.tauff_target = tauff_target

    def get_mode_machine(self):
        if self.mode_machine is None:
            raise RuntimeError("G1 low state is not ready.")
        return self.mode_machine

    def get_current_motor_q(self):
        lowstate = self.lowstate_buffer.GetData()
        return np.array([
            lowstate.motor_state[id].q
            for id in G1_29_JointIndex
        ])

    def get_current_dual_arm_q(self):
        lowstate = self.lowstate_buffer.GetData()
        return np.array([
            lowstate.motor_state[id].q
            for id in G1_29_JointArmIndex
        ])

    def get_current_dual_arm_dq(self):
        lowstate = self.lowstate_buffer.GetData()
        return np.array([
            lowstate.motor_state[id].dq
            for id in G1_29_JointArmIndex
        ])

    def ctrl_dual_arm_go_home(self):
        logger_mp.info("[G1_29_Arm_Internal_Dex1_Controller] ctrl_dual_arm_go_home start...")
        max_attempts = 100
        current_attempts = 0
        with self.ctrl_lock:
            self.q_target = np.zeros(14)

        tolerance = 0.05
        while current_attempts < max_attempts:
            if np.all(np.abs(self.get_current_dual_arm_q()) < tolerance):
                logger_mp.info(
                    "[G1_29_Arm_Internal_Dex1_Controller] both arms have reached the home position."
                )
                break
            current_attempts += 1
            time.sleep(0.05)

    def set_arm_velocity_limit(self, velocity_limit = 30.0):
        '''Set the arm joint velocity limit in radians per second.'''
        velocity_limit = float(velocity_limit)
        if not np.isfinite(velocity_limit) or velocity_limit <= 0.0:
            raise ValueError("arm_velocity_limit must be a positive finite value.")
        self.arm_velocity_limit = velocity_limit

    def _Is_weak_motor(self, motor_index):
        weak_motors = [
            G1_29_JointIndex.kLeftAnklePitch.value,
            G1_29_JointIndex.kRightAnklePitch.value,
            G1_29_JointIndex.kLeftShoulderPitch.value,
            G1_29_JointIndex.kLeftShoulderRoll.value,
            G1_29_JointIndex.kLeftShoulderYaw.value,
            G1_29_JointIndex.kLeftElbow.value,
            G1_29_JointIndex.kRightShoulderPitch.value,
            G1_29_JointIndex.kRightShoulderRoll.value,
            G1_29_JointIndex.kRightShoulderYaw.value,
            G1_29_JointIndex.kRightElbow.value,
        ]
        return motor_index.value in weak_motors

    def _Is_wrist_motor(self, motor_index):
        wrist_motors = [
            G1_29_JointIndex.kLeftWristRoll.value,
            G1_29_JointIndex.kLeftWristPitch.value,
            G1_29_JointIndex.kLeftWristyaw.value,
            G1_29_JointIndex.kRightWristRoll.value,
            G1_29_JointIndex.kRightWristPitch.value,
            G1_29_JointIndex.kRightWristYaw.value,
        ]
        return motor_index.value in wrist_motors
    
    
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