#!/usr/bin/env python3
"""
Audit per-episode capture timing vs action magnitude.

Hypothesis: the collection loop ran at inconsistent real rates across episodes,
but every episode is labelled at one uniform fps. Since actions are per-frame
body-frame deltas (delta ~= arm_speed * dt_between_frames), variable dt means
the SAME physical reach is recorded with different delta magnitudes -- corrupt,
contradictory supervision that makes the deployed 30 Hz policy under-drive.

This reads timestamps + actions directly from the parquet (no video decode) and
tests the prediction:

  corr(mean_dt, mean|dpos|)  ~ +1   -> action scale tracks capture timing:
  corr(n_frames, mean|dpos|) ~ -1      the deltas are a timing artifact, not the
                                       task. Temporal inconsistency confirmed.

If timestamps are synthetic-uniform (all dt equal), the dt correlation is moot;
the frame-count correlation and the raw spread of mean|dpos| then carry the
signal instead.
"""

import argparse

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="Sounderya/ur3_smolvla_dataset")
    args = ap.parse_args()

    ds = LeRobotDataset(args.repo_id)
    fps_meta = float(getattr(ds, "fps", getattr(ds.meta, "fps", float("nan"))))
    hf = ds.hf_dataset

    ts = np.asarray(hf["timestamp"], dtype=np.float64)
    ep = np.asarray(hf["episode_index"])
    act = np.asarray(hf["action"], dtype=np.float64)        # (N, 10)
    try:
        tasks = list(hf["task"])
    except Exception:
        tasks = None

    print(f"declared fps in metadata: {fps_meta:.3f}\n")

    eps = np.unique(ep)
    n_frames, durations, mean_dts, mean_dpos, fps_impl, ep_task = (
        [], [], [], [], [], [])
    for e in eps:
        m = ep == e
        t = ts[m]
        a = act[m]
        order = np.argsort(t)
        t, a = t[order], a[order]
        dt = np.diff(t)
        n_frames.append(len(t))
        durations.append(float(t[-1] - t[0]) if len(t) > 1 else 0.0)
        mean_dts.append(float(dt.mean()) if len(dt) else np.nan)
        fps_impl.append(1.0 / dt.mean() if len(dt) and dt.mean() > 0 else np.nan)
        mean_dpos.append(float(np.linalg.norm(a[:, :3], axis=1).mean()))
        ep_task.append(tasks[np.argmax(m)] if tasks is not None else "")

    n_frames = np.array(n_frames)
    durations = np.array(durations)
    mean_dts = np.array(mean_dts)
    fps_impl = np.array(fps_impl)
    mean_dpos = np.array(mean_dpos) * 1000.0   # mm

    print("per-episode summary (spread across episodes):")
    print(f"  frame count   : min {n_frames.min()}  max {n_frames.max()}  "
          f"std {n_frames.std():.1f}")
    print(f"  duration (s)  : min {durations.min():.2f}  max {durations.max():.2f}  "
          f"std {durations.std():.2f}")
    print(f"  implied fps   : min {np.nanmin(fps_impl):.2f}  max {np.nanmax(fps_impl):.2f}  "
          f"std {np.nanstd(fps_impl):.2f}")
    print(f"  mean|dpos| mm : min {mean_dpos.min():.3f}  max {mean_dpos.max():.3f}  "
          f"std {mean_dpos.std():.3f}  (max/min = {mean_dpos.max()/max(mean_dpos.min(),1e-9):.1f}x)")

    def corr(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 3 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
            return float("nan")
        return float(np.corrcoef(a[ok], b[ok])[0, 1])

    print("\nthe deciding correlations:")
    print(f"  corr(mean_dt , mean|dpos|)  = {corr(mean_dts, mean_dpos):+.3f}   "
          f"(want ~0; ~+1 => deltas are a timing artifact)")
    print(f"  corr(n_frames, mean|dpos|)  = {corr(n_frames.astype(float), mean_dpos):+.3f}   "
          f"(want ~0; ~-1 => fewer frames -> bigger deltas, same reach)")
    print(f"  corr(duration, n_frames)    = {corr(durations, n_frames.astype(float)):+.3f}   "
          f"(want ~+1 at fixed fps; low => fps varies per episode)")

    # The fast vs normal split, ranked by implied fps.
    order = np.argsort(fps_impl)
    print("\nslowest-captured 5 episodes (largest dt):")
    for i in order[:5]:
        print(f"  ep {eps[i]:3d}  fps~{fps_impl[i]:5.1f}  {n_frames[i]:4d} frames  "
              f"{durations[i]:5.1f}s  mean|dpos|={mean_dpos[i]:.3f}mm  {ep_task[i]!r}")
    print("fastest-captured 5 episodes (smallest dt):")
    for i in order[-5:]:
        print(f"  ep {eps[i]:3d}  fps~{fps_impl[i]:5.1f}  {n_frames[i]:4d} frames  "
              f"{durations[i]:5.1f}s  mean|dpos|={mean_dpos[i]:.3f}mm  {ep_task[i]!r}")


if __name__ == "__main__":
    main()