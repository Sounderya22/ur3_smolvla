import sys
from pathlib import Path

# --- Make the cam_planner_ws helpers importable from this folder ---------------
# robotiq_gripper.py, the xbox/ package and config.yaml live there.
DEPS_DIR = Path("/home/raaslab/cam_planner_ws")
for cand in (Path(__file__).parent, DEPS_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import rtde_control
import rtde_receive
from robotiq_gripper import RobotiqGripper
import yaml
import numpy as np
import time
import threading
import os
import math
from xbox.xbox_control import XboxController

# Home joint angles (rad)
HOME_JOINTS_RAD = [-1.016787354146139, -1.5029990312508126, -1.4058880805969238, -1.7803570232787074, 1.5725922584533691, 0.6078798770904541]
GRIPPER_OPEN_POS = 3
GRIPPER_CLOSED_POS = 240

class UR3JoyControl:
    """
    A class to control a UR robot using an Xbox controller.
    Connects directly to the robot via RTDE and Robotiq Gripper,
    matching the interaction style of interactive_planner.py.
    """
    def __init__(self):
        # Load config from config.yaml
        config_path = Path(__file__).parent / "config.yaml"
        if not config_path.exists():
            print(f"ERROR: {config_path} not found.")
            sys.exit(1)
            
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
            
        self.robot_ip = self.config["robot"]["ip"]
        self.gripper_port = self.config.get("robot", {}).get("gripper_port", 63352)
        
        print(f"Connecting to robot at {self.robot_ip}...")
        try:
            self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
            self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
            print("Robot connected!")
        except Exception as e:
            print(f"❌ Failed to connect to robot: {e}")
            sys.exit(1)
            
        print("Connecting to gripper...")
        try:
            self.gripper = RobotiqGripper()
            self.gripper.connect(self.robot_ip, self.gripper_port)
            self.gripper.activate()
            print("Gripper connected!")
        except Exception as e:
            print(f"⚠️ Gripper connection failed: {e}")
            self.gripper = None
            
        self.joy = XboxController()
        
        # Gripper state
        self.gripper_closed = False
        self.prev_a = 0
        self.prev_x = 0
        self.gripper_pos = GRIPPER_OPEN_POS
        
        # Home trigger state
        self.home_trigger = False
        
        self.current_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.step_size = 0.01
        self.running = True
        
        # B button (Circular) logic
        self.circular_trigger = False

    def read_joystick(self):
        """
        Continuously reads input from the Xbox controller.
        Updates `self.current_action` with the latest joystick values.
        """
        while self.running:
            action = np.zeros(7)
            
            # Left stick: X (forward/back), Y (left/right)
            action[1] = -self.joy.LeftJoystickY * self.step_size
            action[0] = self.joy.LeftJoystickX * self.step_size
            
            # Triggers: Z (up/down)
            action[2] = (self.joy.RightTrigger - self.joy.LeftTrigger) * (0.5 * self.step_size)
            
            # Right stick: Rotation RX, RY
            action[5] = -self.joy.RightJoystickY * self.step_size * 2
            action[4] = self.joy.RightJoystickX * self.step_size * 2
            
            # A: toggle gripper
            a = self.joy.A
            if a > 0.5 and self.prev_a <= 0.5:
                self.gripper_closed = not self.gripper_closed
                self.gripper_pos = GRIPPER_CLOSED_POS if self.gripper_closed else GRIPPER_OPEN_POS
                if self.gripper:
                    self.gripper.move(self.gripper_pos, 255, 255)
                print(f"Gripper {'CLOSED' if self.gripper_closed else 'OPEN'}")
            
            # X: home
            x = self.joy.X
            if x > 0.5 and self.prev_x <= 0.5:
                self.home_trigger = True
                print("HOME triggered")
            
            self.prev_a = a
            self.prev_x = x
            action[6] = self.gripper_pos
            
            self.current_action = action
            time.sleep(0.005)

    def circular_motion(self):
        """
        Executes a circular motion relative to the current EE position.
        """
        print("DEBUG: Executing Circular Motion...")
        start_ee = self.rtde_r.getActualTCPPose()
        
        center_x = start_ee[0]
        center_y = start_ee[1]
        radius = self.step_size * 3
        steps = 36
        angle_step = 2 * math.pi / steps
        
        adj_center_x = center_x - radius
        
        for i in range(steps + 1):
            angle = i * angle_step
            target_ee = list(start_ee)
            target_ee[0] = adj_center_x + radius * math.cos(angle)
            target_ee[1] = center_y + radius * math.sin(angle)
            
            self.rtde_c.moveL(target_ee, 0.1, 0.2)
            print("TCP position after movement:", np.round(self.rtde_r.getActualTCPPose(), 6))
            time.sleep(0.05)
        
        print("DEBUG: Circular Motion Complete.")

    def control_robot(self):
        """
        Continuously sends joystick input to move the UR robot.
        """
        print("Control loop started. Use Xbox controller to move the robot.")
        print("Left Stick: Move X/Y, Triggers: Move Z, Right Stick: Rotate X/Y, Bumpers: SPIN Gripper, A: Toggle Gripper, X: HOME, B: Exit")
        
        try:
            while self.running:
                # 1. Handle Home Reset (Y Button / joy.X)
                if self.home_trigger:
                    print("DEBUG: Executing Home Reset...")
                    self.rtde_c.servoStop()
                    self.rtde_c.moveJ(HOME_JOINTS_RAD, 0.5, 0.5)
                    print("TCP position after movement:", np.round(self.rtde_r.getActualTCPPose(), 6))
                    self.home_trigger = False
                    self.circular_trigger = False
                    self.current_action = np.zeros(7)
                    time.sleep(1.0)
                    continue

                # 2. Handle Circular Motion (B Button)
                if self.circular_trigger:
                    self.rtde_c.servoStop()
                    self.circular_motion()
                    self.circular_trigger = False
                    continue

                # 3. Handle Joint-level overrides: Spin (Wrist 3)
                spin_delta = (self.joy.RightBumper - self.joy.LeftBumper) * 0.05
                
                if abs(spin_delta) > 0.01:
                    joints = self.rtde_r.getActualQ()
                    joints[5] += spin_delta
                    self.rtde_c.servoJ(joints, 0.1, 0.1, 0.02, 0.1, 100)
                    # print("TCP position after movement:", np.round(self.rtde_r.getActualTCPPose(), 6))
                else:
                    # 4. Standard Cartesian update
                    action = self.current_action
                    if np.any(action[:6] != 0):
                        curr_pose = self.rtde_r.getActualTCPPose()
                        new_pose = list(curr_pose)
                        for i in range(6):
                            new_pose[i] += action[i]
                        
                        # Use servoL for smooth continuous motion
                        # Parameters: pose, speed, accel, time, lookahead_time, gain
                        self.rtde_c.servoL(new_pose, 0.1, 0.1, 0.02, 0.1, 500)
                        # print("TCP position after movement:", np.round(self.rtde_r.getActualTCPPose(), 6))
                
                time.sleep(0.02)  # 50Hz control loop
        except KeyboardInterrupt:
            self.running = False
            print("Control Interrupted!")
        except Exception as e:
            self.running = False
            print(f"Error in control loop: {e}")
        finally:
            self.rtde_c.servoStop()
            self.rtde_c.stopScript()

    def start(self):
        joystick_thread = threading.Thread(target=self.read_joystick, daemon=True)     
        robot_thread = threading.Thread(target=self.control_robot, daemon=True)       

        joystick_thread.start() 
        robot_thread.start()    
        
        try:
            while self.running:
                # Check for B button to exit gracefully
                if self.joy.B > 0.5:
                    self.running = False
                    print("\nExit button (B) pressed.")
                    break
                time.sleep(0.1)
        except KeyboardInterrupt:
            self.running = False
            print("\nExiting...")

if __name__ == "__main__":
    controller = UR3JoyControl()
    controller.start()
