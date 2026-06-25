#!/usr/bin/env python3
"""
Single source of truth for the SmolVLA state/action convention.

IMPORT THIS from BOTH data collection AND deployment so the
training-time delta computation and the inference-time delta application
are guaranteed identical. (Mismatched conventions are the classic
delta-control bug: loss looks fine, policy looks like it learned nothing.)

Conventions
-----------
Robot pose ("tcp") is the 6D vector returned by RTDE getActualTCPPose():
    [x, y, z, rx, ry, rz]   with (rx,ry,rz) an axis-angle ROTATION VECTOR.

observation.state (10D):
    [ px, py, pz,  r6(0..5),  gripper_width ]
    position in BASE frame; orientation as the 6D rotation rep
    (first two columns of the base->ee rotation matrix); gripper in meters.

action (10D)  -- BODY frame (relative to the CURRENT end-effector, UMI style):
    [ dpx, dpy, dpz,  dr6(0..5),  gripper_width ]
    dp   = R_curr^T @ (p_next - p_curr)          (translation in EE frame)
    dR   = R_curr^T @ R_next                     (relative rotation, EE frame)
    dr6  = 6D rep of dR
    gripper_width = ABSOLUTE target width at the next step (meters)

Inference (apply_action) must compose the SAME way:
    p_next = p_curr + R_curr @ dp
    R_next = R_curr @ dR
"""

import numpy as np
import cv2

# ---------------------------------------------------------------- rotvec <-> R
def rotvec_to_mat(rv):
    """Axis-angle rotation vector (3,) -> rotation matrix (3,3)."""
    R, _ = cv2.Rodrigues(np.asarray(rv, dtype=np.float64).reshape(3, 1))
    return R

def mat_to_rotvec(R):
    """Rotation matrix (3,3) -> axis-angle rotation vector (3,)."""
    rv, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return rv.reshape(3)

# ------------------------------------------------------------------ R <-> 6D
def mat_to_rot6d(R):
    """Rotation matrix (3,3) -> 6D rep = first two columns stacked (6,)."""
    R = np.asarray(R, dtype=np.float64)
    return R[:, :2].T.reshape(-1)          # [col0(3), col1(3)]

def rot6d_to_mat(d6):
    """6D rep (6,) -> rotation matrix (3,3) via Gram-Schmidt."""
    d6 = np.asarray(d6, dtype=np.float64)
    a1, a2 = d6[:3], d6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-9)
    a2 = a2 - np.dot(b1, a2) * b1
    b2 = a2 / (np.linalg.norm(a2) + 1e-9)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1)  # columns b1,b2,b3

# --------------------------------------------------------------- state / action
def pose_to_state(tcp, gripper_width):
    """tcp=[x,y,z,rx,ry,rz] (+gripper meters) -> 10D observation.state."""
    tcp = np.asarray(tcp, dtype=np.float64)
    R = rotvec_to_mat(tcp[3:6])
    return np.concatenate([tcp[:3], mat_to_rot6d(R), [gripper_width]]).astype(np.float32)

def compute_action(tcp_curr, tcp_next, next_gripper_width):
    """Body-frame relative action that moves tcp_curr -> tcp_next. 10D."""
    tcp_curr = np.asarray(tcp_curr, dtype=np.float64)
    tcp_next = np.asarray(tcp_next, dtype=np.float64)
    R_curr = rotvec_to_mat(tcp_curr[3:6])
    R_next = rotvec_to_mat(tcp_next[3:6])
    dp = R_curr.T @ (tcp_next[:3] - tcp_curr[:3])
    dR = R_curr.T @ R_next
    return np.concatenate([dp, mat_to_rot6d(dR), [next_gripper_width]]).astype(np.float32)

def apply_action(tcp_curr, action):
    """Apply a body-frame action to current pose. Returns (tcp_next, gripper_width).

    Use this at DEPLOYMENT: feed getActualTCPPose() as tcp_curr, get a pose
    you can hand straight to servoL/moveL, plus the target gripper width.
    """
    tcp_curr = np.asarray(tcp_curr, dtype=np.float64)
    action = np.asarray(action, dtype=np.float64)
    p_curr = tcp_curr[:3]
    R_curr = rotvec_to_mat(tcp_curr[3:6])
    dp, dr6, gw = action[:3], action[3:9], action[9]
    dR = rot6d_to_mat(dr6)
    p_next = p_curr + R_curr @ dp
    R_next = R_curr @ dR
    tcp_next = np.concatenate([p_next, mat_to_rotvec(R_next)])
    return tcp_next, gw

def state_to_pose(state):
    """10D observation.state -> (tcp=[x,y,z,rx,ry,rz], gripper_width).

    Inverse of pose_to_state, used by the verifier to recover a start pose.
    """
    state = np.asarray(state, dtype=np.float64)
    R = rot6d_to_mat(state[3:9])
    tcp = np.concatenate([state[:3], mat_to_rotvec(R)])
    return tcp, float(state[9])

# state/action dimensionality (shared with the dataset feature spec)
STATE_DIM = 10
ACTION_DIM = 10
STATE_NAMES = ["x", "y", "z", "r6_0", "r6_1", "r6_2", "r6_3", "r6_4", "r6_5", "gripper"]
ACTION_NAMES = ["dx", "dy", "dz", "dr6_0", "dr6_1", "dr6_2", "dr6_3", "dr6_4", "dr6_5", "gripper"]
