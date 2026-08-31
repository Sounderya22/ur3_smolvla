#!/usr/bin/env python3
"""
Dump the dataset's home reference (episode 0, first frames): the exact wrist +
right images and observation.state the policy was trained to act on from home.

Compare these against a LIVE frame/state captured at deploy home. If the images
differ (viewpoint, crop, lighting, or a wrist/right swap) or the state vectors
differ, that's the OOD source making the live policy hedge with ~0.3 mm deltas
instead of the ~3 mm it produces on these dataset frames.

Saves: home_wrist.png, home_right.png  (+ a couple of later steps for context)
Prints: observation.state at frame 0, with field names.
"""

import argparse

import cv2
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset

CAMERAS = ["wrist", "right"]
STATE_NAMES = ["x", "y", "z", "r6_0", "r6_1", "r6_2",
               "r6_3", "r6_4", "r6_5", "gripper"]


def chw_float_to_hwc_bgr(img):
    arr = img.numpy() if hasattr(img, "numpy") else np.asarray(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):      # CHW -> HWC
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = (arr * 255.0).round().clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)        # imwrite wants BGR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="Sounderya/ur3_smolvla_dataset")
    ap.add_argument("--episode", type=int, default=60)
    args = ap.parse_args()

    ds = LeRobotDataset(args.repo_id)
    if hasattr(ds, "episode_data_index") and ds.episode_data_index is not None:
        start = ds.episode_data_index["from"][args.episode].item()
    elif hasattr(ds, "meta") and hasattr(ds.meta, "episodes") and ds.meta.episodes is not None:
        start = int(ds.meta.episodes[args.episode]["dataset_from_index"])
    else:
        indices = np.where(np.array(ds.hf_dataset["episode_index"]) == args.episode)[0]
        start = int(indices[0])

    f0 = ds[start]
    print(f"episode {args.episode} frame 0  task: {f0['task']!r}\n")
    state = f0["observation.state"].numpy()
    print("dataset home observation.state:")
    for name, v in zip(STATE_NAMES, state):
        print(f"  {name:8s} {v:+.5f}")

    # Save home frames plus two later frames so you can see the trajectory start.
    for offset in (0, 10, 25):
        f = ds[start + offset]
        for cam in CAMERAS:
            img = chw_float_to_hwc_bgr(f[f"observation.images.{cam}"])
            tag = "home" if offset == 0 else f"t{offset}"
            fname = f"{tag}_{cam}.png"
            cv2.imwrite(fname, img)
            print(f"  wrote {fname}  shape={img.shape}")

    print("\nNow capture the LIVE equivalents at deploy home (snippet in chat),")
    print("and eyeball home_wrist.png / home_right.png against them.")


if __name__ == "__main__":
    main()