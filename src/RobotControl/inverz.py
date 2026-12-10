import os
import sys
import time
from threading import Thread

import numpy as np
from roboticstoolbox.models.URDF.URDFRobot import URDFRobot
from robot_descriptions import g1_description

from spatialmath import SE3
from scipy.spatial.transform import Rotation

from RobotControl.mujocoViewer import open_g1_mujoco_window
from RobotControl.g1Control import initialize_arm_controller

class G1_29_ArmIK:
    """MuJoCo-based damped-least-squares IK solver for both G1 arms."""

    JOINT_COUNT = 14

    def __init__(self):
        self.robot = URDFRobot(str(g1_description.URDF_PATH))
        
        self.last_q = {}
        
        self.shoulder_offset = {}
        for left in (True, False):
            start = "left_shoulder_pitch_link" if left else "right_shoulder_pitch_link"
            end = "left_rubber_hand" if left else "right_rubber_hand"
            ets = self.robot.ets(start=start, end=end)
            self.shoulder_offset[left] = SE3(ets[0].A()).t
            
        self.capsules = {
            "L_upper": ("left_shoulder_yaw_link",  "left_elbow_link",  0.05),
            "L_fore":  ("left_elbow_link",         "left_rubber_hand", 0.045),
            "R_upper": ("right_shoulder_yaw_link", "right_elbow_link", 0.05),
            "R_fore":  ("right_elbow_link",        "right_rubber_hand", 0.045),
            "torso":   ("pelvis",                  "torso_link",       0.12),
        }
        self.collision_pairs = [
            ("L_upper", "R_upper"), ("L_fore", "R_fore"),
            ("L_fore", "R_upper"),  ("R_fore", "L_upper"),
            ("L_fore", "torso"),    ("R_fore", "torso"),
        ]
        
    def iksolver(self, position, quaternion, leftarm=True):
        if leftarm:
            start_link, end_link = "left_shoulder_pitch_link", "left_rubber_hand"
        else:
            start_link, end_link = "right_shoulder_pitch_link", "right_rubber_hand"

        target_pose = unity_pose_to_urdf(position, quaternion)
        target_pose = SE3.Rt(target_pose.R, target_pose.t + self.shoulder_offset[leftarm])

        arm_ets = self.robot.ets(start=start_link, end=end_link)
        arm_idx = [et.jindex for et in arm_ets if et.isjoint]   
        
        q0 = self.last_q.get(leftarm, np.zeros(arm_ets.n))

        solution = self.robot.ikine_LM(
            target_pose,
            start=start_link,
            end=end_link,
            q0=q0,
            joint_limits=True,
            ilimit=100,
            slimit=10,
            tol=1e-6,
        )

        if solution.success:
            q_full = np.array(self.robot.q, dtype=float).copy()
            q_full[arm_idx] = solution.q

            if self.self_collided(q_full):
                solution.success = False
                solution.reason = "self-collision"
            else:
                self.last_q[leftarm] = solution.q

        if solution.success:
            print("IK solution found:", np.rad2deg(solution.q))
        else:
            print("IK solution not found:", solution.reason)
        return solution
    
    def link_positions(self, q_full):
        Ts = self.robot.fkine_all(q_full)
        return {link.name: T.t for link, T in zip(self.robot.links, Ts)}

    def self_collided(self, q_full):
        pos = self.link_positions(q_full)
        for a, b in self.collision_pairs:
            pa, qa, ra = pos[self.capsules[a][0]], pos[self.capsules[a][1]], self.capsules[a][2]
            pb, qb, rb = pos[self.capsules[b][0]], pos[self.capsules[b][1]], self.capsules[b][2]
            if self.seg_seg_dist(pa, qa, pb, qb) < ra + rb:
                return True
        return False
    
    def seg_seg_dist(self, p1, q1, p2, q2):
        d1, d2, r = q1 - p1, q2 - p2, p1 - p2
        a, e, f = d1 @ d1, d2 @ d2, d2 @ r
        eps = 1e-9
        if a <= eps and e <= eps:
            return np.linalg.norm(r)
        if a <= eps:
            s, t = 0.0, np.clip(f / e, 0, 1)
        else:
            c = d1 @ r
            if e <= eps:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            else:
                b = d1 @ d2
                denom = a * e - b * b
                s = np.clip((b * f - c * e) / denom, 0, 1) if denom > eps else 0.0
                t = (b * s + f) / e
                if t < 0:
                    t, s = 0.0, np.clip(-c / a, 0, 1)
                elif t > 1:
                    t, s = 1.0, np.clip((b - c) / a, 0, 1)
        return np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t))
            
        


UNITY_TO_MUJOCO = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
)

def unity_pose_to_urdf(position, quaternion):
    print("unity_pose_to_urdf called with position:", position, "and quaternion:", quaternion)
    position = np.array(position)
    quaternion = np.array(quaternion)

    rotation = Rotation.from_quat(quaternion).as_matrix()

    position = UNITY_TO_MUJOCO @ position

    rotation = (
        UNITY_TO_MUJOCO
        @ rotation
        @ UNITY_TO_MUJOCO.T
    )

    return SE3.Rt(rotation, position)


def start_teleoperation(simulation_mode=True):
    ik = G1_29_ArmIK()
    if simulation_mode:
        viewer_thread = open_g1_mujoco_window()
        return ik, viewer_thread
    else:
        control_thread = ControlThread()
        control_thread.start()
        return ik, control_thread

class ControlThread(Thread):

    def __init__(self, network_interface="enp0s31f6"):
        super().__init__(name="g1-control-thread", daemon=True)
        self.arm_controller = initialize_arm_controller(network_interface=network_interface)
        
    def start_arms(self):
        self.arm_controller.ctrl_dual_arm_go_home()
        
    def move_arms(self, robot_arm_q, torque=np.zeros(G1_29_ArmIK.JOINT_COUNT)):
        self.arm_controller.ctrl_dual_arm(
            robot_arm_q,
            torque,
        )
        
    
    