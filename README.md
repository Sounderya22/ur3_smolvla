# ur3_smolvla

Real-robot **collection**, **LeRobot dataset build**, and **SmolVLA deploy** for the UR3e + Robotiq Hand-E + two RealSense cameras.

Isaac Lab simulation, Mimic/SkillGen, and USD assets live in a **separate** repo: [`~/workspaces/ur3-vla`](/home/raaslab/workspaces/ur3-vla). Do not merge the two. That repo *produces* sim HDF5 and raw pickles; this repo *consumes* them and talks to the physical arm.

GitHub: [Sounderya22/ur3_smolvla](https://github.com/Sounderya22/ur3_smolvla).

| This repo (`ur3_smolvla`) | Sister repo (`ur3-vla`) |
|---------------------------|-------------------------|
| Xbox teleop, RTDE, RealSense, LeRobot, SmolVLA | Isaac Lab env, USD/URDF, Mimic/SkillGen |
| Conda: `pi0` (collect/build) / `smolvla_deploy` (inference) | Conda: `env_isaaclab` |
| Outputs: LeRobot datasets + closed-loop control | Outputs: HDF5 → raw `.pkl` |

---

## Shared convention

`delta_transforms.py` is the single source of truth. Import it from **both** collection and deploy so training-time `compute_action` and inference-time `apply_action` stay identical.

| Tensor | Dim | Contents |
|--------|-----|----------|
| `observation.state` | 10 | base-frame TCP `[x,y,z]` + 6D rotation (first two columns of \(R\)) + gripper width (m) |
| `action` | 10 | **body-frame** delta `[dpx,dpy,dpz]` + 6D relative rotation + **absolute** gripper width (m) |

Cameras (order and names must match training):

- `observation.images.wrist`
- `observation.images.right`

Resolution **640×480**, 30 Hz. Sim mapping in `ur3-vla`: `camera_2_wrist` → `wrist`, `camera_1_env` → `right`.

Raw episode pickle (written by collection or by `ur3-vla` `export_sim_to_raw.py`):

```text
{"task": str, "frames": [{observation.state, action, observation.images.wrist, observation.images.right}, ...]}
```

---

## Hardware and config

`config.yaml` (not all of this is committed as secrets-safe — treat IPs/serials as lab-local):

- UR3e over RTDE (`robot.ip`, gripper port `63352`)
- RealSense serials: `right`, `left`, `wrist` (only **wrist** and **right** are recorded / used at deploy)
- `workspace_bounds` — every `servoL` target is clipped here

Also needs helpers from `~/cam_planner_ws` (`robotiq_gripper.py`, `xbox/`). Scripts add that path automatically.

Home joints match `ur3-vla` / the Isaac Lab env.

---

## Setup

```bash
cd ~/ur3_smolvla
```

| Work | Conda env |
|------|-----------|
| Collect, Xbox teleop, build LeRobot, inspect/verify | `pi0` |
| Closed-loop SmolVLA | `smolvla_deploy` (lerobot 0.4.4 + RTDE + RealSense) |

Datasets and checkpoints stay **out of git** (`lerobot_data/`, `outputs/`, `*.ckpt`). Push datasets to the Hugging Face Hub.

---

## Collect real demos

Dry-run teleop (no recording):

```bash
conda activate pi0
python xbox_test_teleop.py
```

Record into LeRobot (or raw pickles, depending on the current collector path):

```bash
python collect_smolvla_data.py \
  --repo-id ur3/smolvla_dataset \
  --task "Pick the yellow mug and place it on the plate"
```

`--root` defaults to `./lerobot_data/<repo-id>`. `--resolution W H` defaults to 640 480.

| Control | Action |
|---------|--------|
| Left stick | X / Y |
| Triggers | Z (RT up / LT down) |
| Right stick | RX / RY |
| Bumpers | Wrist (joint 6) |
| **A** | Toggle gripper |
| **X** | Home (not while recording) |
| **Start** | Begin episode |
| **Back** | Stop + save |
| **Y** | Stop + discard |
| **B** (hold) | Quit |

---

## Build a LeRobot dataset from raw pickles

Collection (and sim export) dump one pickle per episode. Encode **offline**, off the robot:

```bash
conda activate pi0
python offline_dataset_builder.py \
  --raw-dir raw_episodes \
  --repo-id mug_smolvla_dataset_v2 \
  --root lerobot_data/mug_smolvla_dataset_v2_built
```

Useful flags:

- `--task "…"` — override the instruction stored in the pickles
- `--world-xy-flip-zshift` — relabel sim TCP into the training world frame (`x'=-x`, `y'=-y`, `z'=z+Δz`). Required for current `ur3-vla` exports. Images unchanged; body-frame actions are recomputed.
- `--min-fps-ratio 0.8` — skip collapsed episodes

Sim pickles from `ur3-vla`:

```bash
# after export_sim_to_raw.py in env_isaaclab
python offline_dataset_builder.py \
  --raw-dir raw_sim_episodes \
  --repo-id sim_mug_skillgen \
  --root lerobot_data/sim_mug_skillgen \
  --world-xy-flip-zshift
```

Round-trip check (replay body-frame actions → recorded poses):

```bash
python verify_dataset.py --self-test
python verify_dataset.py --root lerobot_data/mug_smolvla_dataset_v2_built
```

---

## Deploy SmolVLA

E-stop ready. The script homes with `moveJ`, clips every pose to `workspace_bounds`, and clamps per-step translation.

```bash
conda activate smolvla_deploy
python deploy_smolvla.py \
  --policy-path Sounderya/smolvla-ur3-pickplace \
  --task "Pick the yellow mug and place it on the plate"
```

`--policy-path` is a Hugging Face repo id or a local checkpoint dir. The task string must be one the policy was trained on, e.g.:

- `Pick the yellow mug and place it on the plate`
- `Pick the green mug and place it on the plate`
- `Pick the brush with the black handle and sweep`
- `Pick the brush with the blue handle and sweep`

Ctrl-C (or e-stop) aborts.

If live deltas look tiny vs training, dump the dataset’s home frame and compare to the live home:

```bash
python dump_home_reference.py --repo-id Sounderya/ur3_smolvla_dataset --episode 0
```

---

## Other tools

| Script | Purpose |
|--------|---------|
| `inspect_datasets.py` | Side-by-side sim vs real LeRobot stats (edit `SIM_REPO` / `REAL_REPO` at top) |
| `speed_check.py` | Episode duration / capture-rate sim vs real |
| `episode_timing.py` | Per-episode dt vs action magnitude (timing artifacts) |
| `verify_dataset.py` | `compute_action` ↔ `apply_action` consistency |

---

## Sim → real handoff

From `ur3-vla` (`conda activate env_isaaclab`, Isaac Lab root):

```bash
python -u ~/workspaces/ur3-vla/helper_scripts/export_sim_to_raw.py \
  --task UR3e-MugPickPlace-Skillgen-v0 \
  --input_file ./datasets/mug_demos/generated_skillgen.hdf5 \
  --output_dir ~/ur3_smolvla/raw_sim_episodes \
  --headless --enable_cameras
```

Then run `offline_dataset_builder.py` as above. Several `ur3-vla` helper scripts hardcode `~/ur3_smolvla` so they can import `delta_transforms`. Keep this folder at that path, or update those scripts if you move it.
