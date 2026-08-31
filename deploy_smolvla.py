#!/usr/bin/env python3
"""
Deploy a trained SmolVLA policy on the UR3 (closed-loop, 30 Hz).

This is the inference counterpart of collect_smolvla_data.py. It reuses the
SAME hardware setup (RTDE + Robotiq + two RealSense streams) and the SAME
state/action convention (delta_transforms), so what the policy learned at
training time is applied identically at run time.

Per control step it:
  1. grabs the latest wrist + right camera frames (BGR -> RGB),
  2. reads TCP pose + gripper width  -> 10D observation.state,
  3. asks the policy for a 10D body-frame action (delta pose + gripper width),
  4. composes the delta onto the current pose (dt.apply_action),
  5. clips to workspace_bounds and sends it with servoL,
  6. drives the gripper to the commanded width.

Safety:
  * Robot homes (moveJ) before the policy takes over.
  * Every target pose is clipped to config.yaml:workspace_bounds.
  * Per-step translation is clamped (MAX_STEP_M) so a bad prediction can't fling
    the arm; hold Ctrl-C (or the e-stop) to abort.

Run:
  conda activate smolvla_deploy        # lerobot 0.4.4 + rtde + realsense (cloned pi0)
  python deploy_smolvla.py \
      --policy-path  Sounderya/smolvla-ur3-pickplace \
      --task "Pick the yellow mug and place it on the plate"

Notes:
  * The checkpoint's processor pipeline renames wrist->camera1, right->camera2,
    so only the two RealSense streams in CAMERAS are needed (camera3 is padded).
  * observation.state / action are the 10D convention in delta_transforms.
  * Valid tasks are whatever the policy was trained on, e.g.:
      "Pick the brush with the black handle and sweep"
      "Pick the brush with the blue handle and sweep"
      "Pick the yellow mug and place it on the plate"
      "Pick the green mug and place it on the plate"
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

# --- deps shared with the collector (robotiq_gripper.py, xbox/, config.yaml) ---
DEPS_DIR = Path("/home/raaslab/cam_planner_ws")
for cand in (Path(__file__).parent, DEPS_DIR):
    if str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import cv2
import pyrealsense2 as rs
import rtde_control
import rtde_receive
import torch
from robotiq_gripper import RobotiqGripper

import delta_transforms as dt  # SAME convention as training (apply_action lives here)

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.control_utils import predict_action

# ------------------------------------------------------------------------------
# Must match collect_smolvla_data.py
# ------------------------------------------------------------------------------
CAMERAS = ["wrist", "right"]          # ORDER + names must match the trained features
CONTROL_HZ = 30
WARMUP_FRAMES = 30
DT = 1.0 / CONTROL_HZ
GRIPPER_STROKE_M = 0.085
GRIPPER_OPEN_POS = 3
GRIPPER_CLOSED_POS = 240
GRIPPER_CLOSE_BELOW = 0.030   # below this width -> commit to closed
GRIPPER_OPEN_ABOVE  = 0.08   # above this width -> commit to open
HOME_JOINTS_RAD = [-1.016787354146139, -1.5029990312508126, -1.4058880805969238,
                   -1.7803570232787074, 1.5725922584533691, 0.6078798770904541]

# Safety: reject/clamp any single-step Cartesian jump larger than this (meters).
MAX_STEP_M = 0.05


def gripper_width(pos):
    """Robotiq position (0=open..255=closed) -> opening width in meters."""
    pos = max(0, min(255, pos))
    return (255 - pos) / 255.0 * GRIPPER_STROKE_M


def width_to_pos(width):
    """Opening width in meters -> Robotiq position (0..255)."""
    width = max(0.0, min(GRIPPER_STROKE_M, float(width)))
    return int(round(255 - width / GRIPPER_STROKE_M * 255))


class CameraManager:
    """Threaded RealSense capture; latest BGR frame per camera, non-blocking.

    Identical to the collector so the policy sees the same image pipeline.
    """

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

    # def _camera_thread(self, name, cfg):
    #     print(f"Starting camera '{name}' ({cfg['serial']})...")
    #     pipeline = rs.pipeline()
    #     config = rs.config()
    #     config.enable_device(str(cfg["serial"]))
    #     w, h = cfg["resolution"]
    #     config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, cfg["fps"])
    #     try:
    #         pipeline.start(config)
    #         while self.running:
    #             frames = pipeline.wait_for_frames(timeout_ms=1000)
    #             color = frames.get_color_frame()
    #             if color:
    #                 self.frames[name] = np.asanyarray(color.get_data())
    #     except Exception as e:
    #         print(f"Error in '{name}' camera thread: {e}")
    #     finally:
    #         try:
    #             pipeline.stop()
    #         except Exception:
    #             pass

    def _camera_thread(self, name, cfg):
        print(f"Starting camera '{name}' ({cfg['serial']})...")
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(str(cfg["serial"]))
        w, h = cfg["resolution"]
        config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, cfg["fps"])
        try:
            profile = pipeline.start(config)
            # Match collection: AE on, and don't let it drop brightness to hold fps.
            sensor = profile.get_device().first_color_sensor()
            try:
                sensor.set_option(rs.option.enable_auto_exposure, 1)
                sensor.set_option(rs.option.auto_exposure_priority, 0)
            except Exception as e:
                print(f"  ({name}) could not set AE options: {e}")
            # Discard warmup frames so AE/AWB converge BEFORE the policy sees anything.
            for _ in range(WARMUP_FRAMES):
                pipeline.wait_for_frames(timeout_ms=1000)
            print(f"  ({name}) auto-exposure warmed up.")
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


class UR3SmolVLADeploy:
    def __init__(self, policy_path, task, gripper_threshold):
        self.task = task
        self.gripper_threshold = gripper_threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_device = torch.device(self.device)

        # --- config (robot + cameras + workspace bounds) ----------------------
        config_path = None
        for cand in (Path(__file__).parent / "config.yaml", DEPS_DIR / "config.yaml"):
            if cand.exists():
                config_path = cand
                break
        if config_path is None:
            sys.exit("ERROR: config.yaml not found in script dir or cam_planner_ws.")
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        print(f"Loaded config from {config_path}")

        self.robot_ip = self.config["robot"]["ip"]
        self.gripper_port = self.config.get("robot", {}).get("gripper_port", 63352)
        wb = self.config.get("workspace_bounds", {})
        self.x_bounds = wb.get("x", [-1e9, 1e9])
        self.y_bounds = wb.get("y", [-1e9, 1e9])
        self.z_bounds = wb.get("z", [-1e9, 1e9])

        # --- policy + processor pipelines -------------------------------------
        # The preprocessor (loaded from the same checkpoint) renames cameras
        # (wrist->camera1, right->camera2), tokenizes the task, moves to device
        # and normalizes; the postprocessor un-normalizes the predicted action.
        # Using lerobot's own predict_action guarantees the EXACT preprocessing
        # the policy saw at training time.
        print(f"Loading SmolVLA policy from {policy_path} on {self.device} ...")
        self.policy = SmolVLAPolicy.from_pretrained(policy_path)
        self.policy.to(self.device)
        self.policy.eval()
        self.policy.reset()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=policy_path,
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )
        # Do not override stats: use whatever is stored in the checkpoint.
        print("Policy + processors loaded (checkpoint stats, no override).")

        for i, step in enumerate(self.postprocessor.steps):
            print(f"Step {i}: {type(step).__name__}")
            if hasattr(step, "stats") and step.stats is not None:
                if "action" in step.stats:
                    print("  action mean:", step.stats["action"].get("mean"))
                    print("  action std :", step.stats["action"].get("std"))
                    # print("  action std[:3]:", step.stats["action"].get("std")[:3])

        # --- robot + gripper --------------------------------------------------
        print(f"Connecting to robot at {self.robot_ip} ...")
        self.rtde_r = rtde_receive.RTDEReceiveInterface(self.robot_ip)
        self.rtde_c = rtde_control.RTDEControlInterface(self.robot_ip)
        print("Robot connected.")
        self.gripper = RobotiqGripper()
        self.gripper.connect(self.robot_ip, self.gripper_port)
        self.gripper.activate()
        self.gripper_pos = GRIPPER_OPEN_POS
        self.gripper.move(self.gripper_pos, 255, 255)
        self.gw_history = []
        print("Gripper connected.")

        self.camera_manager = CameraManager(self.config["cameras"], CAMERAS)
        self.running = True
        self.dry_run = False

    # ----------------------------------------------------------------- helpers
    def _build_observation(self, frames, tcp):
        """Raw observation (numpy) for lerobot's predict_action.

        predict_action handles tensor conversion, /255 + HWC->CHW for images,
        batching and device move; the preprocessor then renames/normalizes.
        Images must be HxWxC uint8 RGB; state is the 10D pose+gripper vector.
        """
        state = dt.pose_to_state(tcp, gripper_width(self.gripper_pos))   # (10,)
        obs = {"observation.state": state.astype(np.float32)}
        for cam in CAMERAS:
            # RealSense gives BGR; training stored RGB.
            obs[f"observation.images.{cam}"] = cv2.cvtColor(
                frames[cam], cv2.COLOR_BGR2RGB)
        if not getattr(self, "_dumped", False):
            for cam in CAMERAS:
                bgr = cv2.cvtColor(obs[f"observation.images.{cam}"], cv2.COLOR_RGB2BGR)
                cv2.imwrite(f"live_{cam}.png", bgr)
            print("LIVE state:", np.round(obs["observation.state"], 5))
            self._dumped = True
        return obs

    def _clip_pose(self, tcp_next):
        tcp_next = np.asarray(tcp_next, dtype=np.float64).copy()
        tcp_next[0] = float(np.clip(tcp_next[0], *self.x_bounds))
        tcp_next[1] = float(np.clip(tcp_next[1], *self.y_bounds))
        tcp_next[2] = float(np.clip(tcp_next[2], *self.z_bounds))
        return tcp_next

    # -------------------------------------------------------------------- main
    def run(self):
        print("\n" + "=" * 60)
        print("SmolVLA DEPLOYMENT")
        print(f" Task: {self.task!r}")
        print(f" Cameras: {', '.join(CAMERAS)}   Device: {self.device}")
        print(f" n_action_steps: {self.policy.config.n_action_steps}")
        print(" Homing, then policy takes over. Ctrl-C to abort.")
        print("=" * 60 + "\n")

        # Home before handing control to the policy.
        self.rtde_c.moveJ(HOME_JOINTS_RAD, 0.5, 0.5)
        time.sleep(0.5)

        # Wait for both camera streams to come up.
        t_wait = time.time()
        while not all(c in self.camera_manager.get_latest() for c in CAMERAS):
            if time.time() - t_wait > 10:
                self.shutdown()
                sys.exit("ERROR: cameras did not start within 10 s.")
            time.sleep(0.1)

        try:
            while self.running:
                t0 = time.time()

                frames = self.camera_manager.get_latest()
                if not all(c in frames for c in CAMERAS):
                    time.sleep(DT)
                    continue
                tcp = np.array(self.rtde_r.getActualTCPPose(), dtype=np.float64)

                obs = self._build_observation(frames, tcp)
                with torch.inference_mode():
                    prepared_obs = prepare_observation_for_inference(obs, self.torch_device, self.task)
                    preprocessed_obs = self.preprocessor(prepared_obs)
                    action = self.policy.select_action(preprocessed_obs)
                    print("before postprocess:", action)
                    action = self.postprocessor(action)
                    print("after  postprocess:", action)
                    print("after min/max:", action.min().item(), action.max().item())
                action = action.cpu().numpy().reshape(-1).astype(np.float64)  # (10,)

                tcp_next, gw = dt.apply_action(tcp, action)

                # --- safety: clamp per-step translation, then workspace clip ---
                step = tcp_next[:3] - tcp[:3]
                dist = float(np.linalg.norm(step))
                if dist > MAX_STEP_M:
                    tcp_next[:3] = tcp[:3] + step / dist * MAX_STEP_M

                pre_clip = tcp_next.copy()
                tcp_next = self._clip_pose(tcp_next)
                clip_mag = np.linalg.norm(pre_clip[:3] - tcp_next[:3])
                # print(f"|dpos|={np.linalg.norm(action[:3])*1000:6.2f}mm  "
                #       f"clip={clip_mag*1000:6.2f}mm  dt={time.time()-t0:6.3f}s")
                if not getattr(self, "dry_run", False):
                    self.rtde_c.servoL(list(tcp_next), 0.1, 0.1, DT, 0.1, 500)
                    # tcp_next = self._clip_pose(tcp_next)

                # self.rtde_c.servoL(list(tcp_next), 0.1, 0.1, DT, 0.1, 500)

                # --- gripper: hysteresis (Schmitt trigger) + moving average to kill chatter ---
                # Deadband around the ~0.045 m mean: only commit on a confident
                # prediction; hold state inside the band so noise can't flip it.
                self.gw_history.append(gw)
                if len(self.gw_history) > 8:  # 8-step moving average window to smooth out predictions
                    self.gw_history.pop(0)
                gw_filtered = sum(self.gw_history) / len(self.gw_history)

                if gw_filtered < GRIPPER_CLOSE_BELOW:                 # confidently closed
                    target_pos = GRIPPER_CLOSED_POS
                elif gw_filtered > GRIPPER_OPEN_ABOVE:                # confidently open
                    target_pos = GRIPPER_OPEN_POS
                else:                                        # dead zone -> hold
                    target_pos = self.gripper_pos
                
                # print(f"Gripper: raw_pred={gw:.4f}m, filtered={gw_filtered:.4f}m, target_pos={target_pos} (current_pos={self.gripper_pos})")

                if target_pos != self.gripper_pos:
                    self.gripper_pos = target_pos
                    self.gripper.move(self.gripper_pos, 255, 255)

                time.sleep(max(0, DT - (time.time() - t0)))

        except KeyboardInterrupt:
            print("\nInterrupted.")
        finally:
            self.shutdown()

    def shutdown(self):
        self.running = False
        try:
            self.camera_manager.stop()
        except Exception:
            pass
        try:
            self.rtde_c.servoStop()
            self.rtde_c.stopScript()
        except Exception:
            pass
        print("Stopped.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Deploy SmolVLA on the UR3")
    ap.add_argument("--policy-path", required=True,
                    help="HF repo id (e.g. user/ur3_smolvla) or local checkpoint dir")
    ap.add_argument("--task", default=None,
                    help="Natural-language instruction (must match a trained task)")
    ap.add_argument("--gripper-threshold", type=float,
                    default=GRIPPER_STROKE_M / 2,
                    help="Width (m) below which the gripper closes")
    args = ap.parse_args()

    task = args.task or input("Task / instruction: ").strip()
    if not task:
        sys.exit("A task description is required.")

    UR3SmolVLADeploy(args.policy_path, task, args.gripper_threshold).run()
