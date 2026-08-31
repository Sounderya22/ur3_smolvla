#!/usr/bin/env python3
"""Compare sim vs real episode duration / capture rate.

Reads episode lengths from meta/episodes.jsonl and timestamps from a single
parquet file. Does not load LeRobotDataset or decode video.
"""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SIM_ROOT = Path("lerobot_data/sim_mug_skillgen_v2")
REAL_ROOT = Path("lerobot_data/mug_smolvla_dataset_v2")
FPS = 30.0


def episode_lengths(root: Path) -> np.ndarray:
    lengths = []
    with open(root / "meta" / "episodes.jsonl") as f:
        for line in f:
            line = line.strip()
            if line:
                lengths.append(json.loads(line)["length"])
    return np.array(lengths, dtype=np.float64)


def episode_timestamps(root: Path, episode_idx: int = 0) -> np.ndarray:
    with open(root / "meta" / "info.json") as f:
        info = json.load(f)
    chunk = episode_idx // int(info.get("chunks_size", 1000))
    parquet = root / info["data_path"].format(
        episode_chunk=chunk, episode_index=episode_idx
    )
    col = pq.read_table(parquet, columns=["timestamp"]).column("timestamp")
    return np.asarray(col.to_pylist(), dtype=np.float64).reshape(-1)


def report(name: str, lengths: np.ndarray) -> None:
    print(
        f"{name} frames/episode – mean: {lengths.mean():.1f}, "
        f"median: {np.median(lengths):.1f}, std: {lengths.std():.1f}"
    )


def main() -> None:
    sim_len = episode_lengths(SIM_ROOT)
    real_len = episode_lengths(REAL_ROOT)

    report("SIM ", sim_len)
    report("REAL", real_len)

    print("\nAt 30 FPS that corresponds to:")
    print(f"SIM  mean duration: {sim_len.mean() / FPS:.2f} s")
    print(f"REAL mean duration: {real_len.mean() / FPS:.2f} s")

    sim_ts = episode_timestamps(SIM_ROOT, 0)
    real_ts = episode_timestamps(REAL_ROOT, 0)

    print(
        "SIM  timestamp span:",
        sim_ts[-1] - sim_ts[0],
        "s  (n_frames =",
        len(sim_ts),
        ")",
    )
    print(
        "REAL timestamp span:",
        real_ts[-1] - real_ts[0],
        "s  (n_frames =",
        len(real_ts),
        ")",
    )
    print("SIM  median Δt:", np.median(np.diff(sim_ts)))
    print("REAL median Δt:", np.median(np.diff(real_ts)))


if __name__ == "__main__":
    main()
