#!/usr/bin/env python3
"""
Verify the delta-control convention is internally consistent:
replaying the recorded body-frame actions from the recorded start pose must
reproduce the recorded poses. If the round-trip matches, training-time
(compute_action) and inference-time (apply_action) agree.

Usage:
  python verify_dataset.py --self-test                  # no data needed
  python verify_dataset.py --root lerobot_data/ur3_xxx  # check a real dataset
"""

import argparse
from pathlib import Path
import numpy as np

import delta_transforms as dt


def geodesic_deg(R1, R2):
    """Angle between two rotation matrices, in degrees."""
    R = R1.T @ R2
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def replay(states, actions):
    """Reconstruct poses by compounding actions from state[0]. Returns errors."""
    tcp, _ = dt.state_to_pose(states[0])
    pos_err, rot_err, grip_err = [], [], []
    for t in range(len(states) - 1):
        tcp, gw = dt.apply_action(tcp, actions[t])           # compounded
        tcp_gt, gw_gt = dt.state_to_pose(states[t + 1])
        pos_err.append(np.linalg.norm(tcp[:3] - tcp_gt[:3]))
        rot_err.append(geodesic_deg(dt.rotvec_to_mat(tcp[3:6]),
                                    dt.rotvec_to_mat(tcp_gt[3:6])))
        grip_err.append(abs(gw - gw_gt))
    return np.array(pos_err), np.array(rot_err), np.array(grip_err)


def report(name, pos, rot, grip):
    ok = pos.max() < 1e-4 and rot.max() < 1e-2 and grip.max() < 1e-4
    print(f"[{name}] frames={len(pos)+1}  "
          f"pos_max={pos.max():.2e} m  rot_max={rot.max():.2e} deg  "
          f"grip_max={grip.max():.2e} m  -> {'OK' if ok else 'MISMATCH'}")
    return ok


def self_test(n=200, seed=0):
    """Random smooth trajectory -> compute_action -> replay -> compare."""
    rng = np.random.default_rng(seed)
    tcps = [np.concatenate([rng.uniform(-0.3, 0.3, 3), rng.uniform(-0.5, 0.5, 3)])]
    for _ in range(n - 1):
        tcps.append(tcps[-1] + np.concatenate([rng.normal(0, 0.01, 3),
                                                rng.normal(0, 0.02, 3)]))
    grips = rng.uniform(0, 0.085, n)
    states = [dt.pose_to_state(tcps[t], grips[t]) for t in range(n)]
    actions = [dt.compute_action(tcps[t], tcps[t + 1], grips[t + 1]) for t in range(n - 1)]
    actions.append(dt.compute_action(tcps[-1], tcps[-1], grips[-1]))  # last = identity
    ok = report("self-test", *replay(states, actions))
    return ok


def verify_dataset(root, repo_id=None):
    """Read parquet directly (avoids the lerobot/datasets loader incompatibility)."""
    import glob
    import pandas as pd
    files = sorted(glob.glob(str(Path(root) / "data" / "**" / "*.parquet"), recursive=True))
    if not files:
        print(f"No parquet files under {root}/data")
        return False
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    all_ok = True
    for ep in sorted(df["episode_index"].unique()):
        sub = df[df["episode_index"] == ep].sort_values("frame_index")
        states = np.stack(sub["observation.state"].to_numpy())
        actions = np.stack(sub["action"].to_numpy())
        if len(states) < 2:
            print(f"[ep {ep}] too short, skipped")
            continue
        all_ok &= report(f"ep {ep}", *replay(states, actions))
    print("\n" + ("ALL EPISODES CONSISTENT" if all_ok else "INCONSISTENCY FOUND"))
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root", default=None)
    ap.add_argument("--repo-id", default="ur3/smolvla_dataset")
    args = ap.parse_args()

    if args.self_test or not args.root:
        ok = self_test()
    if args.root:
        ok = verify_dataset(args.root, args.repo_id)
    raise SystemExit(0 if ok else 1)
