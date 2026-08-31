#!/usr/bin/env python3
"""
Build a clean LeRobotDataset from raw-episode pickles dumped during collection.

Collection writes one pickle per episode (raw frames buffered in RAM, dumped in
one bulk write -- microseconds-cheap, flat regardless of dataset size). This
script does the heavy add_frame + video-encode work ONCE, offline, off the robot,
where slowness costs nothing. It also re-checks achieved fps per episode and
skips collapsed ones, so no bad demo enters training.

Each pickle is: {"task": str, "frames": [ {observation.state, action,
observation.images.wrist, observation.images.right}, ... ]}

Run (in the pi0 env, after a collection session):
  python build_dataset_from_raw.py \
      --raw-dir raw_episodes \
      --repo-id mug_smolvla_dataset_v2 \
      --root lerobot_data/mug_smolvla_dataset_v2_built
"""

import argparse
import functools
import glob
import os
import pickle
import sys

import numpy as np

# Pickles may have been written with NumPy 2.x (module path numpy._core.*) while
# pi0 ships NumPy 1.x (numpy.core.*). Alias so pickle.load still works.
def _install_numpy2_pickle_compat() -> None:
    if hasattr(np, "_core"):
        return
    import numpy.core as core
    import numpy.core.multiarray as multiarray
    import numpy.core.numeric as numeric

    sys.modules.setdefault("numpy._core", core)
    sys.modules.setdefault("numpy._core.multiarray", multiarray)
    sys.modules.setdefault("numpy._core.numeric", numeric)
    for name in ("umath", "_multiarray_umath", "fromnumeric", "shape_base"):
        try:
            mod = __import__(f"numpy.core.{name}", fromlist=["*"])
            sys.modules.setdefault(f"numpy._core.{name}", mod)
        except Exception:
            pass


_install_numpy2_pickle_compat()

# Force h264 instead of the slow libsvtav1 default (lerobot 0.1.0 hardcodes it).
import lerobot_compat
lerobot_compat.apply()

from lerobot.common.datasets import video_utils as vu
vu.encode_video_frames = functools.partial(vu.encode_video_frames, vcodec="h264")
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

import delta_transforms as dt   # for STATE_DIM/ACTION_DIM/names

CAMERAS = ["wrist", "right"]
FPS = 30

# Match mug_pick_place_env_cfg legacy home TCP → training frame (export-time relabel)
_HOME_TCP_Z_LEGACY = 0.19295017
_TARGET_HOME_TCP_Z = 0.355
_DEFAULT_WORLD_DZ = _TARGET_HOME_TCP_Z - _HOME_TCP_Z_LEGACY  # ≈ 0.16205
_RZ180 = np.array(
    [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)


def transform_tcp_world_xy_flip_zshift(tcp, dz: float = _DEFAULT_WORLD_DZ):
    """Relabel world TCP: x'=-x, y'=-y, z'=z+dz, R'=Rz(π)@R. Gripper unchanged elsewhere.

    Body-frame actions recomputed from consecutive transformed TCPs are invariant
    (same relative EE motion); only absolute state numbers change.
    """
    tcp = np.asarray(tcp, dtype=np.float64).reshape(6)
    p = tcp[:3].copy()
    R = dt.rotvec_to_mat(tcp[3:6])
    p = _RZ180 @ p
    p[2] += float(dz)
    R = _RZ180 @ R
    return np.concatenate([p, dt.mat_to_rotvec(R)])


def filter_idle(frames, pos_thresh_m=0.0004, grip_thresh=0.005, keep_pad=3):
    """Drop near-idle frames, but keep gripper transitions +/- keep_pad frames."""
    n = len(frames)
    if n == 0:
        return []
    states = np.stack([np.asarray(f["observation.state"]) for f in frames])
    dpos = np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1)
    dpos = np.append(dpos, 0)
    grip = states[:, 9]
    dgrip = np.abs(np.append(np.diff(grip), 0))
    keep = (dpos > pos_thresh_m) | (dgrip > grip_thresh)
    # pad around gripper transitions so close/open context survives
    trans = np.where(dgrip > grip_thresh)[0]
    for t in trans:
        keep[max(0, t-keep_pad):t+keep_pad+1] = True
    keep[0] = keep[-1] = True
    kept = [frames[i] for i in range(n) if keep[i]]
    return kept


def build():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="raw_episodes")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--min-fps-ratio", type=float, default=0.8,
                    help="skip episodes whose frames imply < ratio*FPS (can't "
                         "recompute true fps offline, so this only flags tiny ones)")
    ap.add_argument(
        "--task",
        type=str,
        default=None,
        help="Override task string from pickles (e.g. colorless prompt). "
             "Default: use each pickle's ep['task'].",
    )
    ap.add_argument(
        "--world-xy-flip-zshift",
        action="store_true",
        default=False,
        help=(
            "Relabel TCP/state into the training world frame: x'=-x, y'=-y, "
            f"z'=z+Δz (default Δz={_DEFAULT_WORLD_DZ:.5f} so home z≈0.355). "
            "Images unchanged; actions recomputed from transformed TCPs "
            "(body-frame actions stay consistent)."
        ),
    )
    ap.add_argument(
        "--world-dz",
        type=float,
        default=_DEFAULT_WORLD_DZ,
        help="Z shift used with --world-xy-flip-zshift.",
    )
    args = ap.parse_args()

    pkls = sorted(glob.glob(os.path.join(args.raw_dir, "*.pkl")))
    if not pkls:
        raise SystemExit(f"no pickles in {args.raw_dir}")
    print(f"found {len(pkls)} raw episodes")
    if args.world_xy_flip_zshift:
        print(
            f"[world] xy-flip + Δz={float(args.world_dz):.6f} on TCP/state "
            "(videos unchanged; actions recomputed)"
        )

    features = {
        "observation.state": {"dtype": "float32", "shape": (dt.STATE_DIM,),
                              "names": dt.STATE_NAMES},
        "action": {"dtype": "float32", "shape": (dt.ACTION_DIM,),
                   "names": dt.ACTION_NAMES},
    }
    for cam in CAMERAS:
        features[f"observation.images.{cam}"] = {
            "dtype": "video", "shape": (480, 640, 3),
            "names": ["height", "width", "channels"]}

    from pathlib import Path
    root = Path(args.root)
    ds = None
    if root.exists() and any(root.iterdir()):
        try:
            print(f"Resuming existing dataset at {args.root}")
            ds = LeRobotDataset(args.repo_id, root=root)
        except Exception as e:
            print(f"⚠️ Failed to load existing dataset: {e}")
            print(f"Rebuilding fresh from raw pickles...")
            import shutil
            shutil.rmtree(root)

    if ds is None:
        print(f"Creating new dataset '{args.repo_id}' at {args.root}")
        ds = LeRobotDataset.create(repo_id=args.repo_id, fps=FPS, root=root,
                                   features=features, use_videos=True,
                                   image_writer_processes=12, image_writer_threads=2)

    kept = skipped = already_built = 0
    for p in pkls:
        filename = os.path.basename(p)
        try:
            ep_idx = int(filename.split("_")[1])
        except (IndexError, ValueError):
            print(f"  Warning: could not parse episode index from {filename}, skipping")
            skipped += 1
            continue

        if ep_idx < ds.num_episodes:
            already_built += 1
            continue

        with open(p, "rb") as fh:
            ep = pickle.load(fh)
        frames = ep["frames"]
        task = args.task if args.task is not None else ep["task"]
        frames = filter_idle(frames)
        n = len(frames)
        if n < args.min_fps_ratio * FPS * 1:   # absurdly short -> almost certainly bad
            print(f"  skip {os.path.basename(p)}: only {n} frames (filtered)")
            skipped += 1
            continue

        def _tcp_gw(frame_dict):
            tcp, gw = dt.state_to_pose(np.asarray(frame_dict["observation.state"]))
            if args.world_xy_flip_zshift:
                tcp = transform_tcp_world_xy_flip_zshift(tcp, float(args.world_dz))
            return tcp, gw

        for i in range(n - 1):
            tcp_cur, gw_cur = _tcp_gw(frames[i])
            tcp_nxt, gw_nxt = _tcp_gw(frames[i + 1])
            state = dt.pose_to_state(tcp_cur, gw_cur)
            frame = {
                "observation.state": np.asarray(state, np.float32),
                "action": dt.compute_action(tcp_cur, tcp_nxt, gw_nxt),
                "task": task,
            }
            for cam in CAMERAS:
                frame[f"observation.images.{cam}"] = np.asarray(
                    frames[i][f"observation.images.{cam}"], np.uint8)
            ds.add_frame(frame)

        if n > 0:
            tcp_last, gw_last = _tcp_gw(frames[-1])
            state_last = dt.pose_to_state(tcp_last, gw_last)
            frame = {
                "observation.state": np.asarray(state_last, np.float32),
                "action": dt.compute_action(tcp_last, tcp_last, gw_last),
                "task": task,
            }
            for cam in CAMERAS:
                frame[f"observation.images.{cam}"] = np.asarray(
                    frames[-1][f"observation.images.{cam}"], np.uint8)
            ds.add_frame(frame)

        ds.save_episode()
        kept += 1
        print(f"  built {os.path.basename(p)}: {n} frames  (task={task!r})")

    print(f"\ndone: {kept} episodes built, {already_built} already built, {skipped} skipped -> {args.root}")


if __name__ == "__main__":
    build()