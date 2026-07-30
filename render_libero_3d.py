"""Render VGA-style ground-truth 3D supervision (metric depth + camera
intrinsics/extrinsics) for the LIBERO suites by replaying demonstrations in the
simulator.

Supports all four LIBERO suites: spatial, object, goal, long (LIBERO-Long / libero_10).

For each frame of each demo we set the recorded MuJoCo state, render the two
cameras (agentview + eye-in-hand) with depth on, and read the camera matrices
straight from the simulator. RGB, depth, K and E are therefore aligned per frame.

Requires: LIBERO on PYTHONPATH, robosuite, an EGL/OSMesa GL backend.
Example:
    cd $LIBERO_ROOT
    PYTHONPATH=$LIBERO_ROOT MUJOCO_GL=egl python render_libero_3d.py --suite object
    # --suite all  renders every downloaded suite; --max-demos N for a quick test
"""
import argparse
import json
import os

import h5py
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils import camera_utils as cu

# suite alias -> LIBERO benchmark key / dataset sub-folder name
SUITE_TO_BENCH = {
    "spatial": "libero_spatial",
    "object": "libero_object",
    "goal": "libero_goal",
    "long": "libero_10",
}
CAMS = ["agentview", "robot0_eye_in_hand"]   # view0 = agentview, view1 = eye-in-hand
RES = 224                                    # matches VGGT/VGA


def render_task(suite_key, bench_suite, task_id, src_dir, out_dir, max_demos=None):
    task = bench_suite.get_task(task_id)
    name = task.name
    src = os.path.join(src_dir, name + "_demo.hdf5")
    out = os.path.join(out_dir, name + ".hdf5")
    if os.path.exists(out):
        print(f"[skip] {name} (exists)"); return
    if not os.path.exists(src):
        print(f"[warn] missing source demo: {src}"); return

    bddl = bench_suite.get_task_bddl_file_path(task_id)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=RES, camera_widths=RES,
                             camera_names=CAMS, camera_depths=True)
    env.reset()
    sim = env.env.sim
    # intrinsics are fixed per camera+resolution -> compute once
    intr = np.stack([cu.get_camera_intrinsic_matrix(sim, c, RES, RES) for c in CAMS]).astype(np.float32)

    hs = h5py.File(src, "r")
    demos = sorted(hs["data"].keys(), key=lambda x: int(x.split("_")[1]))
    if max_demos is not None:
        demos = demos[:max_demos]
    try:
        lang = json.loads(hs["data"].attrs["problem_info"])["language_instruction"]
    except Exception:
        lang = name

    os.makedirs(out_dir, exist_ok=True)
    tmp = out + ".tmp"
    with h5py.File(tmp, "w") as ho:
        ho.attrs["suite"] = suite_key
        ho.attrs["task_name"] = name
        ho.attrs["task_index"] = task_id
        ho.attrs["language_instruction"] = lang
        # CONVENTION (verified by 0-error reprojection round-trip):
        #   intrinsics K: pinhole, pixel (u=col, v=row).
        #   extrinsics: camera->world 4x4, OpenCV (+Z into scene, +X right, +Y down);
        #     robosuite get_camera_extrinsic_matrix already applies diag(1,-1,-1).
        #   depth: metric meters. Unproject: world = E @ (z * Kinv @ [u,v,1]).
        ho.create_dataset("intrinsics", data=intr)          # (2,3,3), fixed
        for dk in demos:
            d = hs["data"][dk]
            states = d["states"][()]
            actions = d["actions"][()].astype(np.float32)
            state = np.concatenate([d["obs"]["ee_states"][()], d["obs"]["gripper_states"][()]],
                                   axis=1).astype(np.float32)   # 8-D proprio
            T = states.shape[0]

            rgb = np.empty((T, len(CAMS), RES, RES, 3), np.uint8)
            depth = np.empty((T, len(CAMS), RES, RES), np.float16)   # meters
            extr = np.empty((T, len(CAMS), 4, 4), np.float32)        # cam->world per frame

            # NOTE: no per-demo env.reset() -- set_state_from_flattened fully overrides
            # the scene, and resetting would invalidate the cached `sim` handle.
            for t in range(T):
                sim.set_state_from_flattened(states[t]); sim.forward()
                obs = env.env._get_observations(force_update=True)
                for ci, c in enumerate(CAMS):
                    rgb[t, ci] = obs[c + "_image"]
                    depth[t, ci] = cu.get_real_depth_map(sim, obs[c + "_depth"])[..., 0].astype(np.float16)
                    extr[t, ci] = cu.get_camera_extrinsic_matrix(sim, c)

            g = ho.create_group(dk)
            g.create_dataset("rgb", data=rgb, compression="gzip", compression_opts=4)
            g.create_dataset("depth", data=depth, compression="gzip", compression_opts=4)
            g.create_dataset("extrinsics", data=extr)
            g.create_dataset("action", data=actions)
            g.create_dataset("state", data=state)
            print(f"  [{suite_key}/{name}] {dk}: T={T} depth[{float(depth.min()):.2f},{float(depth.max()):.2f}]m")
    os.replace(tmp, out)   # atomic -> resumable (only appears when a task is fully done)
    hs.close(); env.close()
    print(f"[done] {suite_key}/{name} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all",
                    help="spatial | object | goal | long | all (comma-separated also ok)")
    ap.add_argument("--tasks", default=None, help="comma-separated task ids (default: all in suite)")
    ap.add_argument("--max-demos", type=int, default=None, help="limit demos per task (for testing)")
    ap.add_argument("--datasets-dir", default=None,
                    help="LIBERO datasets root (default: get_libero_path('datasets'))")
    ap.add_argument("--out-dir", default="/root/workspace/libero_3d",
                    help="output root; files go to <out-dir>/<suite>/<task>.hdf5")
    args = ap.parse_args()

    datasets_dir = args.datasets_dir or get_libero_path("datasets")
    suites = list(SUITE_TO_BENCH) if args.suite == "all" else args.suite.split(",")
    bench = benchmark.get_benchmark_dict()

    for suite_key in suites:
        if suite_key not in SUITE_TO_BENCH:
            print(f"[warn] unknown suite '{suite_key}' (use: {', '.join(SUITE_TO_BENCH)})"); continue
        bench_key = SUITE_TO_BENCH[suite_key]
        bench_suite = bench[bench_key]()
        src_dir = os.path.join(datasets_dir, bench_key)
        out_dir = os.path.join(args.out_dir, suite_key)
        ids = range(bench_suite.n_tasks) if args.tasks is None else [int(x) for x in args.tasks.split(",")]
        print(f"=== suite={suite_key} ({bench_key}) tasks={list(ids)} src={src_dir} ===")
        for tid in ids:
            render_task(suite_key, bench_suite, tid, src_dir, out_dir, max_demos=args.max_demos)


if __name__ == "__main__":
    main()
