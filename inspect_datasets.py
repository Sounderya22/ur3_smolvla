#!/usr/bin/env python
"""
Inspect sim and real LeRobot datasets side-by-side.
Run this before any mixed training.
"""

import torch
import numpy as np
from collections import Counter
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# -------------------------------------------------
# Config – change these if needed
# -------------------------------------------------
SIM_REPO  = "Sounderya/sim_mug_skillgen_v3"
REAL_REPO = "Sounderya/mug_smolvla_dataset_v2"

def summarize_dataset(name, ds, max_samples=2000):
    print(f"\n{'='*60}")
    print(f"DATASET: {name}")
    print(f"{'='*60}")

    print(f"Number of frames : {len(ds)}")
    print(f"Number of episodes: {ds.num_episodes if hasattr(ds, 'num_episodes') else 'N/A'}")

    # ----- Keys -----
    sample = ds[0]
    print("\n--- Keys in one sample ---")
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k:40s} shape={tuple(v.shape)} dtype={v.dtype}")
        else:
            print(f"  {k:40s} type={type(v)}")

    # ----- Action & State ranges -----
    print("\n--- Collecting action / state statistics ---")
    actions, states = [], []
    n = min(len(ds), max_samples)

    for i in range(n):
        s = ds[i]
        actions.append(s["action"].numpy())
        states.append(s["observation.state"].numpy())

    actions = np.stack(actions)
    states  = np.stack(states)

    print(f"\nAction shape: {actions.shape}")
    print(f"  min : {actions.min(axis=0)}")
    print(f"  max : {actions.max(axis=0)}")
    print(f"  mean: {actions.mean(axis=0)}")
    print(f"  std : {actions.std(axis=0)}")

    print(f"\nState shape: {states.shape}")
    print(f"  min : {states.min(axis=0)}")
    print(f"  max : {states.max(axis=0)}")
    print(f"  mean: {states.mean(axis=0)}")
    print(f"  std : {states.std(axis=0)}")

    # ----- Image keys -----
    print("\n--- Image keys ---")
    img_keys = [k for k in sample.keys() if "image" in k.lower()]
    for k in img_keys:
        v = sample[k]
        if isinstance(v, torch.Tensor):
            print(f"  {k}: shape={tuple(v.shape)} dtype={v.dtype} "
                  f"min={v.min().item():.3f} max={v.max().item():.3f}")
        else:
            print(f"  {k}: type={type(v)}")

    # ----- Task / language -----
    if "task" in sample:
        print(f"\nExample task string: {sample['task']}")

    return {
        "actions": actions,
        "states": states,
        "keys": list(sample.keys()),
        "img_keys": img_keys,
    }


def compare(sim_info, real_info):
    print(f"\n{'='*60}")
    print("COMPARISON")
    print(f"{'='*60}")

    # Keys
    sim_keys  = set(sim_info["keys"])
    real_keys = set(real_info["keys"])
    print("\nKeys only in sim :", sorted(sim_keys - real_keys))
    print("Keys only in real:", sorted(real_keys - sim_keys))
    print("Common keys      :", sorted(sim_keys & real_keys))

    # Action dim
    print(f"\nAction dim  – sim: {sim_info['actions'].shape[1]}, real: {real_info['actions'].shape[1]}")
    print(f"State dim   – sim: {sim_info['states'].shape[1]}, real: {real_info['states'].shape[1]}")

    # Image keys
    print(f"\nImage keys – sim : {sim_info['img_keys']}")
    print(f"Image keys – real: {real_info['img_keys']}")

    # Rough range comparison
    print("\n--- Action range comparison (min / max) ---")
    print("sim :", sim_info["actions"].min(), "→", sim_info["actions"].max())
    print("real:", real_info["actions"].min(), "→", real_info["actions"].max())

    print("\n--- State range comparison (min / max) ---")
    print("sim :", sim_info["states"].min(), "→", sim_info["states"].max())
    print("real:", real_info["states"].min(), "→", real_info["states"].max())


def main():
    print("Loading SIM dataset...")
    sim_ds = LeRobotDataset(SIM_REPO)

    print("Loading REAL dataset...")
    real_ds = LeRobotDataset(REAL_REPO)

    sim_info  = summarize_dataset("SIM  – " + SIM_REPO,  sim_ds)
    real_info = summarize_dataset("REAL – " + REAL_REPO, real_ds)

    compare(sim_info, real_info)

    print("\nDone. Review the output above before proceeding to mixed training.")


if __name__ == "__main__":
    main()