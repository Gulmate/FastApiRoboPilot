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
        
    def iksolver(self, position, quaternion, leftarm=True):
        
        if leftarm:
            start_link = "left_shoulder_pitch_link"
            end_link = "left_rubber_hand"
        else:
            start_link = "right_shoulder_pitch_link"
            end_link = "right_rubber_hand"
        
        target_pose = unity_pose_to_urdf(position, quaternion)
                
        arm_ets = self.robot.ets(start=start_link, end=end_link)
        
        for et in arm_ets:
            if et.isjoint:
                print(et.jindex, et.name if hasattr(et, "name") else et)

        solution = self.robot.ikine_LM(
            target_pose,
            start=start_link,
            end=end_link,
            q0=np.zeros(arm_ets.n),
            joint_limits=True,
            ilimit=100,
            slimit=10,
            tol=1e-6
        )

        if solution.success:
            print("IK solution found:")
            print("Joint angles (rad):", solution.q)
            print("Joint angles (deg):", np.rad2deg(solution.q))
            return solution
        else:
            print("IK solution not found:", solution.reason)
            return solution
            
        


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



def start_teleoperation(mode=0):
    if mode == 0:
        ik = G1_29_ArmIK()
        viewer_thread = open_g1_mujoco_window()
        ik.current_joint_positions = viewer_thread.get_current_arm_joint_positions()
        return ik, viewer_thread
    elif mode == 1:
        arm_controller = initialize_arm_controller()
        arm_controller.start()
        arm_controller.set_arm_velocity_limit(0.5)
        arm_controller.set_arm_torque_limit(0.5)
        arm_controller.ctrl_dual_arm_go_home()

    raise ValueError(f"Unsupported teleoperation mode: {mode}")