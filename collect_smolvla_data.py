#!/usr/bin/env python3
"""
Xbox-teleop data collection for SmolVLA (LeRobot v2 dataset format).

Extends xbox_test_teleop.py: same Cartesian teleop, but records demonstrations
into a LeRobotDataset that SmolVLA can train on directly.

What gets recorded per frame:
  - observation.images.wrist / observation.images.right : two RealSense streams
  - observation.state : absolute TCP pose (x,y,z,rx,ry,rz) + gripper width  (7D)
  - action            : RELATIVE EE delta (dx..drz) + gripper width          (7D)
  - task              : natural-language instruction (asked at startup)

A live OpenCV window shows both camera feeds + recording status while you collect.

Controls (Xbox):
  Left stick      : move X / Y
  Triggers        : move Z (RT up / LT down)
  Right stick     : rotate RX / RY
  Bumpers         : spin wrist (joint 6)
  A               : toggle gripper open / closed
  X               : go to HOME (only allowed while NOT recording)
  Start           : begin recording an episode
  Back (Select)   : stop + SAVE current episode
  Y               : stop + DISCARD current episode (re-do it)
  B (hold)        : quit the program

Run:
  conda activate pi0
  python collect_smolvla_data.py --repo-id ur3/pick_place --task "Pick up the cube"
"""

import rtde_control
import rtde_receive
import yaml
from pathlib import Path
import numpy as np
import time
import threading
import sys
import argparse

# --- Make the cam_planner_ws helpers importable from this folder ---------------
# robotiq_gripper.py, the xbox/ package and config.yaml live there.
DEPS_DIR = Path("/home/raaslab/cam_planner_ws")
for cand in (Path(__file__).parent, DEPS_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from robotiq_gripper import RobotiqGripper
from xbox.xbox_control import XboxController
import cv2
import pyrealsense2 as rs
import lerobot_compat
lerobot_compat.apply()  # let resume/append work with datasets>=4.x (see module docstring)
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import delta_transforms as dt  # shared state/action convention (train == inference)
import functools
from lerobot.common.datasets import video_utils as vu

# lerobot 0.1.0 hardcodes vcodec='libsvtav1' (AV1) in encode_video_frames and
# gives no way to pass it through create(). PyAV software-encoding AV1 in-process
# is what made save_episode take minutes. Pin libx264 instead (~10x faster encode,
# trains identically).
vu.encode_video_frames = functools.partial(vu.encode_video_frames, vcodec="libx264")

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------
# Which two of the three configured cameras to record (and show).
CAMERAS = ["wrist", "right"]

HOME_JOINTS_RAD = [-1.016787354146139, -1.5029990312508126, -1.4058880805969238,
                   -1.7803570232787074, 1.5725922584533691, 0.6078798770904541]

CONTROL_HZ = 30                # control + recording rate (matches camera fps)
DT = 1.0 / CONTROL_HZ
STEP_SIZE = 0.01               # teleop translation step
GRIPPER_OPEN_POS = 3           # robotiq position: open
GRIPPER_CLOSED_POS = 240       # robotiq position: closed
GRIPPER_STROKE_M = 0.085       # 2F-85 max opening width (meters)


def gripper_width(pos):
    """Robotiq position (0=open..255=closed) -> opening width in meters."""
    pos = max(0, min(255, pos))
    return (255 - pos) / 255.0 * GRIPPER_STROKE_M


class CameraManager:
    """Threaded RealSense capture; latest BGR frame per camera, non-blocking."""

    def __init__(self, camera_configs, cameras):
        self.frames = {}
        self.running = True
        self.threads = []
        for name in cameras:
            if name not in camera_configs:
                print(f"Camera '{name}' not in config.yaml, skipping.")
                continue
            t = threading.Thread(target=self._camera_thread,
                                 args=(name, camera_configs[name]), daemon=True)
            self.threads.append(t)
            t.start()

    def _camera_thread(self, name, cfg):
        print(f"Starting camera '{name}' ({cfg['serial']})...")
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(str(cfg["serial"]))
        w, h = cfg["resolution"]
        config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, cfg["fps"])
        try:
            pipeline.start(config)
            while self.running:
                frames = pipeline.wait_for_frames(timeout_ms=1000)
                color = frames.get_color_frame()
                if color:
                    self.frames[name] = np.asanyarray(color.get_data())
        except Exception as e:
            print(f"Error in '{name}' camera thread: {e}")
        finally:
            try:
                pipeline.stop()
            except Exception:
                pass

    def get_latest(self):
        return dict(self.frames)

    def stop(self):
        self.running = False
        for t in self.threads:
            t.join(timeout=2.0)


class UR3SmolVLACollect:
    def __init__(self, repo_id, task, root, resolution):
        self.task = task
        self.task_slug = task.replace(" ", "_")[:30]
        h, w = resolution[1], resolution[0]   # config is [width, height]

        # --- Load config (robot + cameras) ------------------------------------
        config_path = None
        for cand in (Path(__file__).parent / "config.yaml", DEPS_DIR / "config.yaml"):
            if cand.exists():
                config_path = cand
                break
        if config_path is None:
            print("ERROR: config.yaml not found in script dir or cam_planner_ws.")
            sys.exit(1)
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        print(f"Loaded config from {config_path}")

        self.robot_ip = self.config["robot"]["ip"]
        self.gripper_port = self.config.get("robot", {}).get("gripper_port", 63352)

        # --- Scan existing raw episodes to find current episode count ---------
        import glob
        import os
        os.makedirs("raw_episodes", exist_ok=True)
        self.episode_saved = len(glob.glob("raw_episodes/*.pkl"))

        # --- Connect robot + gripper ------------------------------------------
        print(f"Connecting to robot at {self.robot_ip}...")
        try:
            self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
            self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
            print("Robot connected!")
            self.gripper = RobotiqGripper()
            self.gripper.connect(self.robot_ip, self.gripper_port)
            self.gripper.activate()
            print("Gripper connected!")
        except Exception as e:
            print(f"Connection error: {e}")
            sys.exit(1)

        self.joy = XboxController()
        self.camera_manager = CameraManager(self.config["cameras"], CAMERAS)

        # --- Teleop / collection state ----------------------------------------
        self.gripper_closed = False
        self.gripper_pos = GRIPPER_OPEN_POS
        self.prev_a = 0
        self.prev_x = 0
        self.prev_start = 0
        self.prev_back = 0
        self.prev_y = 0
        self.current_action = np.zeros(7)   # [dx..drz, gripper_pos] from joystick
        self.step_size = STEP_SIZE
        self.running = True

        self.recording = False
        self.home_trigger = False
        self._buf = []

    # ------------------------------------------------------------------ joystick
    def read_joystick(self):
        while self.running:
            action = np.zeros(7)
            action[1] = -self.joy.LeftJoystickY * self.step_size
            action[0] = self.joy.LeftJoystickX * self.step_size
            action[2] = (self.joy.RightTrigger - self.joy.LeftTrigger) * (0.5 * self.step_size)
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

            # X: home (only when idle)
            x = self.joy.X
            if x > 0.5 and self.prev_x <= 0.5:
                if self.recording:
                    print("Ignoring HOME while recording (save/discard first).")
                else:
                    self.home_trigger = True
                    print("HOME triggered")

            # Start: begin recording
            start = self.joy.Start
            if start > 0.5 and self.prev_start <= 0.5 and not self.recording:
                self._buf = []
                self._ep_start_t = time.time()
                self.recording = True
                print(f"\n🔴 RECORDING episode {self.episode_saved} ...")

            # Back: save episode
            back = self.joy.Back
            if back > 0.5 and self.prev_back <= 0.5 and self.recording:
                self._finish_episode(save=True)
                print(f"\n� Recording SAVED")

            # Y: discard episode
            y = self.joy.Y
            if y > 0.5 and self.prev_y <= 0.5 and self.recording:
                self._finish_episode(save=False)
                print(f"\n Recording DISCARDED")

            # B: quit
            if self.joy.B > 0.5:
                self.running = False
                print("\nB pressed -> quitting.")

            self.prev_a, self.prev_x = a, x
            self.prev_start, self.prev_back, self.prev_y = start, back, y
            action[6] = self.gripper_pos
            self.current_action = action
            time.sleep(0.005)

    def _finish_episode(self, save):
        """Flag set from joystick thread; actual save happens in main loop."""
        # Defer the (slow) save to the control loop to avoid threading issues.
        self._pending = "save" if save else "discard"

    # --------------------------------------------------------------------- main
    def collect(self):
        print("\n" + "=" * 60)
        print("SmolVLA DATA COLLECTION")
        print(f" Raw Directory: raw_episodes")
        print(f" Task: {self.task!r}")
        print(f" Cameras: {', '.join(CAMERAS)}")
        print(" Start=record  Back=save  Y=discard  X=home  A=grip  B=quit")
        print("=" * 60 + "\n")

        threading.Thread(target=self.read_joystick, daemon=True).start()
        self._pending = None
        prev_frame = None   # buffered frame for relative-action computation

        win = "SmolVLA Data Collection"
        # cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        try:
            while self.running:
                t0 = time.time()

                # --- handle save/discard requested from joystick --------------
                if self._pending is not None:
                    if prev_frame is not None and self._pending == "save":
                        # last frame: no future pose -> identity body-frame delta
                        self._add_frame(prev_frame, prev_frame["tcp"],
                                        prev_frame["grip_w"])
                    if self._pending == "save":
                        import pickle, os, time as _t
                        os.makedirs("raw_episodes", exist_ok=True)
                        ep = self.episode_saved
                        dur = _t.time() - self._ep_start_t          # set when recording starts
                        fps_actual = len(self._buf) / dur if dur else 0
                        if fps_actual < 0.8 * CONTROL_HZ:
                            print(f"⚠️ BAD DEMO {fps_actual:.1f} fps — discarding")
                        else:
                            with open(f"raw_episodes/ep_{ep:06d}_{self.task_slug}.pkl", "wb") as fh:
                                pickle.dump({"task": self.task, "frames": self._buf}, fh)
                            self.episode_saved += 1
                            print(f"✓ saved raw ep {ep} ({len(self._buf)} frames, {fps_actual:.1f} fps)")
                    else:
                        print("🗑  Discarded episode.\n")

                    self.recording = False
                    self._pending = None
                    self._buf = []
                    prev_frame = None
                    continue

                # --- home reset ----------------------------------------------
                if self.home_trigger:
                    self.rtde_c.servoStop()
                    self.rtde_c.moveJ(HOME_JOINTS_RAD, 0.5, 0.5)
                    self.home_trigger = False
                    self.current_action = np.zeros(7)
                    time.sleep(0.5)
                    continue

                # --- robot control -------------------------------------------
                spin = (self.joy.RightBumper - self.joy.LeftBumper) * 0.05
                if abs(spin) > 0.01:
                    joints = self.rtde_r.getActualQ()
                    joints[5] += spin
                    self.rtde_c.servoJ(joints, 0.1, 0.1, DT, 0.1, 300)
                else:
                    act = self.current_action
                    if np.any(act[:6] != 0):
                        pose = self.rtde_r.getActualTCPPose()
                        new_pose = [pose[i] + act[i] for i in range(6)]
                        self.rtde_c.servoL(new_pose, 0.1, 0.1, DT, 0.1, 500)

                # --- data capture --------------------------------------------
                # frames = self.camera_manager.get_latest()
                # have_all = all(c in frames for c in CAMERAS)
                # tcp = np.array(self.rtde_r.getActualTCPPose(), dtype=np.float32)
                # grip_w = gripper_width(self.gripper_pos)

                # if self.recording and have_all:
                #     cur = {
                #         "tcp": tcp,
                #         "grip_w": grip_w,
                #         "images": {c: frames[c].copy() for c in CAMERAS},
                #     }
                #     if prev_frame is not None:
                #         # action = body-frame delta that moves prev pose -> this pose
                #         self._add_frame(prev_frame, cur["tcp"], cur["grip_w"])
                #     prev_frame = cur

                # # --- live window ---------------------------------------------
                # # self._show(frames, win)
                # # if cv2.waitKey(1) & 0xFF == ord('q'):
                # #     self.running = False

                # time.sleep(max(0, DT - (time.time() - t0)))
                t_cap0 = time.time()
                frames = self.camera_manager.get_latest()
                have_all = all(c in frames for c in CAMERAS)
                tcp = np.array(self.rtde_r.getActualTCPPose(), dtype=np.float32)
                grip_w = gripper_width(self.gripper_pos)
                t_cap = time.time() - t_cap0

                t_add = 0.0
                if self.recording and have_all:
                    cur = {
                        "tcp": tcp, "grip_w": grip_w,
                        "images": {c: frames[c].copy() for c in CAMERAS},
                    }
                    if prev_frame is not None:
                        t_add0 = time.time()
                        self._add_frame(prev_frame, cur["tcp"], cur["grip_w"])
                        t_add = time.time() - t_add0
                    prev_frame = cur

                busy = time.time() - t0
                if self.recording and busy > 1.5 * DT:
                    print(f"SLOW: total={busy*1000:6.1f}ms  cap={t_cap*1000:5.1f}ms  "
                          f"add_frame={t_add*1000:6.1f}ms")

                time.sleep(max(0, DT - (time.time() - t0)))

        except KeyboardInterrupt:
            print("\nInterrupted.")
        finally:
            self.running = False
            try:
                self.camera_manager.stop()
                self.rtde_c.servoStop()
                self.rtde_c.stopScript()
            except Exception:
                pass
            cv2.destroyAllWindows()
            print("Done. Raw episodes saved in raw_episodes/")

    def _add_frame(self, fr, tcp_next, next_grip_w):
        """Add a buffered frame; action is the body-frame delta fr.tcp -> tcp_next."""
        state = dt.pose_to_state(fr["tcp"], fr["grip_w"])
        action = dt.compute_action(fr["tcp"], tcp_next, next_grip_w)
        frame = {"observation.state": state, "action": action, "task": self.task}
        for c in CAMERAS:
            # RealSense gives BGR; LeRobot/SmolVLA expect RGB
            frame[f"observation.images.{c}"] = cv2.cvtColor(fr["images"][c],
                                                            cv2.COLOR_BGR2RGB)
        self._buf.append(frame)

    def _show(self, frames, win):
        tiles = []
        for c in CAMERAS:
            img = frames.get(c)
            img = img.copy() if img is not None else np.zeros((480, 640, 3), np.uint8)
            cv2.putText(img, c, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0), 2)
            tiles.append(img)
        canvas = np.hstack(tiles) if tiles else np.zeros((480, 640, 3), np.uint8)
        status = "● REC" if self.recording else "○ idle"
        color = (0, 0, 255) if self.recording else (200, 200, 200)
        cv2.putText(canvas, f"{status}  ep:{self.episode_saved}  {self.task}",
                    (10, canvas.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    color, 2)
        cv2.imshow(win, canvas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="SmolVLA teleop data collection")
    ap.add_argument("--repo-id", default="ur3/smolvla_dataset",
                    help="LeRobot dataset repo id (e.g. ur3/pick_place)")
    ap.add_argument("--task", default=None,
                    help="Natural-language instruction for the episodes")
    ap.add_argument("--root", default=None,
                    help="Dataset directory (default: ./lerobot_data/<repo-id>)")
    ap.add_argument("--resolution", type=int, nargs=2, default=[640, 480],
                    metavar=("W", "H"), help="Recorded image size")
    args = ap.parse_args()

    task = args.task or input("Task / instruction for this dataset: ").strip()
    if not task:
        print("A task description is required for SmolVLA.")
        sys.exit(1)

    root = args.root or (Path(__file__).parent / "lerobot_data" /
                         args.repo_id.replace("/", "_"))

    UR3SmolVLACollect(args.repo_id, task, root, args.resolution).collect()
