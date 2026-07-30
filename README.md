# libero-3d

Ground-truth **3D supervision** (metric depth + camera intrinsics/extrinsics) for **all four LIBERO suites** — `spatial`, `object`, `goal`, and `long` (LIBERO-Long / `libero_10`) — rendered by replaying the official demonstrations in the simulator. Intended for VGGT / VGA-style **3D-aware VLA** training (depth head + camera head supervision).

> This repo contains the **generation code and a verification notebook only** — not the datasets.

## Why

LIBERO demonstrations ship with RGB + proprioception + actions, but **no depth and no camera parameters**. VGA obtains these *"directly from the simulation engine"*. This repo reproduces that: for every frame of every demo we set the recorded MuJoCo state, render the two cameras with depth enabled, and read the camera matrices straight from the simulator — so **RGB, depth, K and E are aligned per frame**.

## What it produces

Per suite, one HDF5 per task (`<out>/<suite>/<task>.hdf5`), groups `demo_0..demo_49`:

| field | shape (per frame) | dtype | meaning |
|---|---|---|---|
| `rgb` | (2, 224, 224, 3) | uint8 | RGB, 2 views |
| `depth` | (2, 224, 224) | float16 | **metric depth (m)** |
| `extrinsics` | (2, 4, 4) | float32 | **camera→world** (OpenCV) |
| `intrinsics`\* | (2, 3, 3) | float32 | pinhole K |
| `state` | (8,) | float32 | proprioception (ee 6 + gripper 2) |
| `action` | (7,) | float32 | Δpose(6) + gripper(1) |

`*` `intrinsics` is fixed, stored once per file. View order: **0 = `agentview` (fixed 3rd-person), 1 = `robot0_eye_in_hand` (wrist)**.

### Conventions (verified: 0-error reprojection round-trip)

- `intrinsics` K: pinhole, pixel `(u=col, v=row)`.
- `extrinsics`: **camera→world**, OpenCV (+X right, +Y down, +Z into scene). robosuite `get_camera_extrinsic_matrix` already applies the `diag(1,-1,-1)` axis fix.
- `depth`: metric meters (z-depth). Unproject: `world = E @ (z * K⁻¹ @ [u, v, 1])`.
- For VGGT camera-head targets (`extri_intri_to_pose_encoding`, which expects **world→camera** 3×4), **invert**: `w2c = inv(extrinsics)[:, :3, :4]`.

## Requirements

- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) on `PYTHONPATH`
- `robosuite` (1.4.x), a GL backend (`MUJOCO_GL=egl` or `osmesa`)
- `numpy`, `h5py`, `Pillow`, `matplotlib` (verification notebook)

## Usage

### 1. Download the official demos (per suite)

```python
from huggingface_hub import snapshot_download
snapshot_download("yifengzhu-hf/LIBERO-datasets", repo_type="dataset",
                  local_dir="<LIBERO>/libero/datasets",
                  allow_patterns="libero_object/*")   # libero_spatial/* , libero_goal/* , libero_10/*
```
Each suite is ~7 GB (10 tasks × 50 demos, with per-frame MuJoCo states).

### 2. Render GT 3D

```bash
cd <LIBERO_ROOT>
PYTHONPATH=<LIBERO_ROOT> MUJOCO_GL=egl python render_libero_3d.py --suite all
# one suite:   --suite object
# quick test:  --suite object --tasks 0 --max-demos 1
# custom out:  --out-dir /path/to/libero_3d
```
Output goes to `<out-dir>/<suite>/<task>.hdf5`. Per-task files are written atomically → **resumable** (re-run skips finished tasks).

### 3. Verify the method

Open `verify_method.ipynb`, set `SUITE`, run all cells. Three independent checks:

| check | guarantees | pass |
|---|---|---|
| **[A]** reprojection round-trip | depth · K · E mutually consistent | ~0 px |
| **[B]** end-effector projection | both cameras share one world frame | red × on gripper |
| **[C]** replay fidelity | rendered RGB matches original demo (no drift) | small mean\|Δpix\|, `as-is` ≪ `flip` |

## Files

- `render_libero_3d.py` — generation (replay-render) for all four suites.
- `verify_method.ipynb` — method verification (geometry + replay-fidelity + visualization).

## Notes

- All 500 demos per suite are used (50 × 10). `long` maps to the LIBERO benchmark key `libero_10`.
- `agentview` extrinsic is fixed across frames; `robot0_eye_in_hand` varies (arm-mounted).
- The two views differ in depth scale by ~10× (agentview ~0.7–2.8 m vs wrist ~0.04–0.5 m) — worth normalizing for a depth head.
