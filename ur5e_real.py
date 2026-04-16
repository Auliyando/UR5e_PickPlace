import rclpy
from rclpy.node import Node
import onnxruntime as ort
import numpy as np
import time
import requests
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose2D

MODEL_PATH = "/home/aul/ros2_humble/model/model__4v0.onnx"
CONTROLLER_TOPIC = '/joint_trajectory_controller/joint_trajectory' 

ISAAC_ORDER = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'
]

HOME_POSE = np.array([0.0, -1.57, 0.0, -1.57, 0.0, 0.0], dtype=np.float32)
INITIAL_JOINT_POS = np.array([-1.0471975511966,-1.48352986419518,2.0943951023932,-2.00712863979348,-1.39626340159546,0], dtype=np.float32)
TARGET_PICK  = np.array([0.28,-0.25,0.01], dtype=np.float32)
TARGET_PLACE = np.array([0.62,0.26,0.02], dtype=np.float32)

LIFT_OFFSET = np.array([0.0, 0.0, 0.3], dtype=np.float32)

TIMEOUT_SEC = 20.0          
STAGNATION_CHECK_RATE = 3.5
STAGNATION_THRESHOLD = 0.005 

class CleanSequenceNode(Node):
    def __init__(self):
        super().__init__('clean_sequence_node')

        try:
            self.session = ort.InferenceSession(MODEL_PATH)
            self.input_name = self.session.get_inputs()[0].name
            print("                                                                             ")
            print("                        Starting Pick and Place Task                         ")
            print("                                                                             ")
            print(f"Model Loaded -- Initiating Starting Position")
        except Exception as e:
            print(f"Error Load Model: {e}")
            exit()

        self.action_scale = 0.5    
        self.alpha = 0.1           
        self.cmd_duration = 0.7    

        self.joint_dirs = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

        self.sub_joint = self.create_subscription(JointState, '/joint_states', self.cb_joints, 10)
        self.pub_traj = self.create_publisher(JointTrajectory, CONTROLLER_TOPIC, 10)

        self.current_joints = np.zeros(6, dtype=np.float32)
        self.current_vel = np.zeros(6, dtype=np.float32)
        
        self.last_action = np.zeros(6, dtype=np.float32)
        self.filtered_action = np.zeros(6, dtype=np.float32)
        
        self.msg_received = False
        
        self.phase = 1 
        self.phase_initialized = False

        self.start_pos_captured = None      
        self.phase_start_time = 0             
        self.TRANSITION_TIME = 25.0 
        
        self.last_check_time = 0
        self.last_check_joints = None

        self.raspi_url = "http://192.168.0.91:5000"

        from tf2_ros import Buffer, TransformListener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.base_frame = 'base_link'
        self.ee_frame = 'tool0'

        self.dynamic_target_pick = np.array([0.764,-0.191,0.04], dtype=np.float32)
        self.dynamic_target_yaw = 0.0 
        self.sub_apriltag = self.create_subscription(Pose2D, '/target_pick_coord', self.cb_apriltag, 10)

        self.create_timer(0.7, self.control_loop) 

    def cb_joints(self, msg):
        try:
            pos_dict = dict(zip(msg.name, msg.position))
            vel_dict = dict(zip(msg.name, msg.velocity))
            sorted_pos = []
            sorted_vel = []
            for name in ISAAC_ORDER:
                sorted_pos.append(pos_dict[name])
                sorted_vel.append(vel_dict[name])
            self.current_joints = np.array(sorted_pos, dtype=np.float32)
            self.current_vel = np.array(sorted_vel, dtype=np.float32)
            self.msg_received = True
        except KeyError:
            pass

    def cb_apriltag(self, msg):
        self.dynamic_target_pick = np.array([msg.x, msg.y, 0.04], dtype=np.float32)
        self.dynamic_target_yaw = msg.theta

    def init_new_phase(self):
        self.phase_start_time = time.time()
        self.start_pos_captured = self.current_joints.copy()
        self.last_check_time = time.time()
        self.last_check_joints = self.current_joints.copy()
        self.phase_initialized = True

    def get_ee_coords(self):
        try:
            trans = self.tf_buffer.lookup_transform(self.base_frame, self.ee_frame, rclpy.time.Time())
            x = trans.transform.translation.x
            y = trans.transform.translation.y
            z = trans.transform.translation.z
            return x, y, z
        except Exception:
            return None, None, None

    def control_loop(self):
        if not self.msg_received: return
        
        sim_joints = self.current_joints * self.joint_dirs
        sim_vel = self.current_vel * self.joint_dirs

        if self.phase == 1:
            dist_error = np.linalg.norm(sim_joints - INITIAL_JOINT_POS)
            if dist_error > 0.1: 
                self.publish_command(INITIAL_JOINT_POS * self.joint_dirs, duration=7.0)
            else:
                print("PHASE 1 COMPLETE: Initial Position Reached")
                self.phase = 2
                self.phase_initialized = False

        elif self.phase == 2:
            if not self.phase_initialized:
                print("-----------------------------------------------------------------------------")
                print("PHASE 2 START: Reaching Pick Location")
                self.init_new_phase()

            finished = self.run_ai_sequence(sim_joints, sim_vel, self.dynamic_target_pick)
            
            if finished:
                coords = self.get_ee_coords()
                coord_str = f"X: {coords[0]:.5f}, Y: {coords[1]:.5f}, Z: {coords[2]:.5f}" if coords[0] is not None else "TF Unavailable"
                print(f"PHASE 2 COMPLETE. Duration: {time.time() - self.phase_start_time:.2f}s | Final EE Pos -> {coord_str}")
                
                self.phase = 3
                self.phase_initialized = False
                print("-----------------------------------------------------------------------------")

        elif self.phase == 3:
            if not self.phase_initialized:
                print("PHASE 3 START: Aligning Yaw & Grasping")
                self.init_new_phase()
                self.gripper_triggered = False

                aligned_joints = self.current_joints.copy()
                YAW_OFFSET = 0.0 

                TARGET_YAW_RAD = self.dynamic_target_yaw + YAW_OFFSET
                aligned_joints[5] = TARGET_YAW_RAD 

                self.publish_command(aligned_joints * self.joint_dirs, duration=1.0)
                print(f"Meluruskan orientasi gripper secara dinamis ke {TARGET_YAW_RAD:.3f} rad...")

            elapsed = time.time() - self.phase_start_time

            if elapsed > 1.0 and not self.gripper_triggered:
                try:
                    requests.get(f"{self.raspi_url}/close", timeout=2.0)
                    print("HTTP Request Sent: Gripper menutup...")
                except Exception as e:
                    print(f"HTTP Error: {e}")
                self.gripper_triggered = True

            if elapsed < 3.0:
                return 

            else:
                print(f"PHASE 3 COMPLETE")
                self.phase = 4
                self.phase_initialized = False
                print("-----------------------------------------------------------------------------")
        # elif self.phase == 3:
        #     if not self.phase_initialized:
        #         print("PHASE 3 START: Aligning Yaw & Grasping")
        #         self.init_new_phase()
        #         self.gripper_triggered = False
        #         aligned_joints = self.current_joints.copy()
        #         TARGET_YAW_RAD = 0.0 
        #         aligned_joints[5] = TARGET_YAW_RAD 
        #         self.publish_command(aligned_joints * self.joint_dirs, duration=1.0)
        #         print(f"Meluruskan orientasi gripper ke {TARGET_YAW_RAD} radian...")

        #     elapsed = time.time() - self.phase_start_time

        #     if elapsed > 1.0 and not self.gripper_triggered:
        #         try:
        #             requests.get(f"{self.raspi_url}/close", timeout=2.0)
        #             print("HTTP Request Sent: Gripper menutup...")
        #         except Exception as e:
        #             print(f"HTTP Error: {e}")
        #         self.gripper_triggered = True

        #     if elapsed < 3.0:
        #         return 

        #     else:
        #         print(f"PHASE 3 COMPLETE")
        #         self.phase = 4
        #         self.phase_initialized = False
        #         print("-----------------------------------------------------------------------------")

        elif self.phase == 4:
            if not self.phase_initialized:
                print("PHASE 4 START: Reaching Place Location")
                self.init_new_phase()

            finished = self.run_ai_sequence(sim_joints, sim_vel, TARGET_PLACE)
            
            if finished:
                coords = self.get_ee_coords()
                coord_str = f"X: {coords[0]:.5f}, Y: {coords[1]:.5f}, Z: {coords[2]:.5f}" if coords[0] is not None else "TF Unavailable"
                print(f"PHASE 4 COMPLETE. Duration: {time.time() - self.phase_start_time:.2f}s | Final EE Pos -> {coord_str}")
                
                self.phase = 5
                self.phase_initialized = False
                print("-----------------------------------------------------------------------------")

        elif self.phase == 5:
            if not self.phase_initialized:
                print("PHASE 5 START: Realeasing & Lifting")
                self.init_new_phase()
                try:
                    requests.get(f"{self.raspi_url}/open", timeout=2.0)
                    print("HTTP Request Sent: Gripper Terbuka...")
                except Exception as e:
                    print(f"HTTP Error: {e}")

            if (time.time() - self.phase_start_time) < 2.0:
                return 

            else:
                print(f"|PHASE 5 COMPLETE")
                self.phase = 6
                self.phase_initialized = False
            
                print("-----------------------------------------------------------------------------")

        elif self.phase == 6:
            print("                                                                             ")
            print("                         Pick and Place Task Complete                        ")
            print("                                                                             ")
            self.phase = 7
            return

    def run_ai_sequence(self, sim_joints, sim_vel, target_coords):
        target_ideal_ai = self.get_ai_target(sim_joints, sim_vel, target_coords)

        elapsed = time.time() - self.phase_start_time
        progress = elapsed / self.TRANSITION_TIME
        if progress > 1.0: progress = 1.0

        final_command_isaac = ((1.0 - progress) * self.start_pos_captured) + (progress * target_ideal_ai)
        final_command_real = final_command_isaac * self.joint_dirs
        
        is_done = False
        if (time.time() - self.last_check_time) > STAGNATION_CHECK_RATE:
            movement = np.linalg.norm(sim_joints - self.last_check_joints)
            
            if movement < STAGNATION_THRESHOLD and elapsed > 2.0: 
                is_done = True
            
            self.last_check_joints = sim_joints.copy()
            self.last_check_time = time.time()

        if not is_done:
            self.publish_command(final_command_real, duration=self.cmd_duration)
            
        return is_done

    def get_ai_target(self, sim_joints, sim_vel, target):
        obs = np.concatenate([
            sim_joints - HOME_POSE, 
            sim_vel, 
            target, 
            self.last_action
        ]).astype(np.float32).reshape(1, -1)
        
        raw_output = self.session.run(None, {self.input_name: obs})[0][0]
        smooth_action = (self.alpha * raw_output) + ((1.0 - self.alpha) * self.filtered_action)
        self.filtered_action = smooth_action
        self.last_action = raw_output 
        
        target = HOME_POSE + (smooth_action * self.action_scale)
        return target

    def publish_command(self, target_joints, duration):
        traj = JointTrajectory()
        traj.joint_names = ISAAC_ORDER 
        point = JointTrajectoryPoint()
        point.positions = target_joints.tolist()
        calc_velocities = (target_joints - self.current_joints[:6]) / duration
        point.velocities = calc_velocities.tolist()
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
        
        traj.points.append(point)
        self.pub_traj.publish(traj)

def main():
    rclpy.init()
    node = CleanSequenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()