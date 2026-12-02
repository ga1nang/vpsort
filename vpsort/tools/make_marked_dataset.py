"""Write the training datasets of one batch from the recorded one (the source is only read, never changed).

  uv run --no-sync python vpsort/tools/make_marked_dataset.py --batch 1              # -> datasets/vp_b1_marked
  uv run --no-sync python vpsort/tools/make_marked_dataset.py --batch 1 --mode e2e   # -> datasets/vp_b1_e2e

marked: every scene-camera frame gets the marker (tools/markers.draw_marker) at the episode's labelled target
        position (labels/b<N>_targets.csv, first frame), held fixed for the whole episode. Task per episode:
        "Pick the marked item and place it in the white bin" / "... black bin".
e2e:    no marker; only episodes whose commanded bin is the item's correct bin (items_seen.csv, primary card);
        task "Pick an item and place it in the correct bin".
Both modes go through the same writer (decode -> optional marker -> H.264 CRF 23), so marked and unmarked data
have the same encoding history. Wrist images, state and action are copied unchanged; fps and features are
identical to the source.

--jitter-px J (marked only, default 0): shift each episode's marker by a random offset of up to J px
(fixed for the episode, seeded by --seed and the episode), so the policy does not rely on exact placement.
The offsets used are logged in vpsort/logs/<output>_markers.csv.

Afterwards it loads the new dataset, checks episodes/frames/codec/tasks, and saves 5 sample scene frames to
vpsort/logs/<output>_samples/.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402
from label_targets import read_labels  # noqa: E402
from make_schedule import read_schedule  # noqa: E402
from markers import draw_marker  # noqa: E402

SCENE, WRIST = "observation.images.scene", "observation.images.wrist"
AUTO_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
E2E_TASK = "Pick an item and place it in the correct bin"
CHUNK = 64  # frames decoded at once per camera


def marked_task(bin_: str) -> str:
    return f"Pick the marked item and place it in the {bin_} bin"


def episode_plan(mode: str, batch: int, n_eps: int, labels_path: Path, jitter: float, seed: int) -> list[dict]:
    """One entry per source episode to copy: source index, task, marker point (or None)."""
    schedule = read_schedule(hw.PROJECT / "schedule" / f"batch{batch}.csv")
    correct = {r["item_id"]: r["correct_bin"] for r in hw.read_items()}
    plan = []
    if mode == "e2e":
        for row in schedule[:n_eps]:
            if row["bin"] == correct[row["target_item"]]:
                plan.append({"src": row["episode_idx"], "row": row, "task": E2E_TASK, "point": None})
        return plan
    labels = read_labels(labels_path)
    missing = [r["episode_idx"] for r in schedule[:n_eps] if labels.get(r["episode_idx"], {}).get("source") not in ("auto", "click")]
    if missing:
        raise SystemExit(f"episodes without a target label in {labels_path}: {missing} (run label_targets.py)")
    for row in schedule[:n_eps]:
        lab = labels[row["episode_idx"]]
        x, y = float(lab["target_cx"]), float(lab["target_cy"])
        dx = dy = 0.0
        if jitter > 0:
            rng = np.random.default_rng([seed, batch, row["episode_idx"]])
            r, a = jitter * np.sqrt(rng.random()), 2 * np.pi * rng.random()  # uniform in a disk
            dx, dy = r * np.cos(a), r * np.sin(a)
        plan.append({"src": row["episode_idx"], "row": row, "task": marked_task(row["bin"]),
                     "point": (x + dx, y + dy), "label": (x, y), "offset": (dx, dy)})  # fmt: skip
    return plan


def decode_episode(src, ep: int, key: str):
    """Yield (start, frames uint8 N x H x W x 3 RGB) chunks of one camera for one source episode."""
    from lerobot.datasets.video_utils import decode_video_frames

    meta = src.meta.episodes[ep]
    n = int(meta["length"])
    t0 = float(meta[f"videos/{key}/from_timestamp"])
    path = src.root / src.meta.get_video_file_path(ep, key)
    for s in range(0, n, CHUNK):
        ts = [t0 + i / src.meta.fps for i in range(s, min(n, s + CHUNK))]
        frames = decode_video_frames(path, ts, src.tolerance_s, src._video_backend, return_uint8=True)
        yield s, frames.permute(0, 2, 3, 1).numpy()


def write(src_root: Path, out_root: Path, plan: list[dict], log_path: Path | None) -> None:
    from lerobot.datasets import LeRobotDataset

    src = LeRobotDataset(f"{hw.LOCAL_NAMESPACE}/{src_root.name}", root=src_root)
    features = {k: v for k, v in src.meta.features.items() if k not in AUTO_KEYS}
    dst = LeRobotDataset.create(
        repo_id=f"{hw.LOCAL_NAMESPACE}/{out_root.name}", fps=src.meta.fps, features=features, root=out_root,
        robot_type=src.meta.info.get("robot_type"), use_videos=True, rgb_encoder=hw.rgb_encoder(),
        streaming_encoding=True,
    )  # fmt: skip
    data = src.hf_dataset.with_format("numpy")
    log = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "w", newline="")
        lw = csv.writer(log)
        lw.writerow(["new_episode", "source_episode", "scene_id", "target_item", "bin", "label_x", "label_y",
                     "offset_x", "offset_y", "marker_x", "marker_y"])  # fmt: skip
    t_start = time.time()
    try:
        for new_ep, p in enumerate(plan):
            ep = p["src"]
            meta = src.meta.episodes[ep]
            a, b = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
            rows = data[a:b]
            if not (rows["episode_index"] == ep).all():
                raise RuntimeError(f"source rows {a}:{b} are not episode {ep}")
            wrist = dict(decode_episode(src, ep, WRIST))
            for s, scene in decode_episode(src, ep, SCENE):
                wr = wrist[s]
                for i in range(len(scene)):
                    img = scene[i] if p["point"] is None else draw_marker(scene[i], *p["point"])
                    dst.add_frame({
                        "action": rows["action"][s + i], "observation.state": rows["observation.state"][s + i],
                        SCENE: img, WRIST: wr[i], "task": p["task"],
                    })  # fmt: skip
            dst.save_episode()
            if log is not None:
                lw.writerow([new_ep, ep, p["row"]["scene_id"], p["row"]["target_item"], p["row"]["bin"],
                             *(f"{v:.1f}" for v in (*p["label"], *p["offset"], *p["point"]))])  # fmt: skip
            el = time.time() - t_start
            print(f"\r   episode {new_ep + 1}/{len(plan)}  ({el / 60:.1f} min, "
                  f"~{el / (new_ep + 1) * (len(plan) - new_ep - 1) / 60:.0f} min left)", end="", flush=True)
        print()
    finally:
        dst.finalize()
        if log is not None:
            log.close()


def verify(out_root: Path, plan: list[dict], samples_dir: Path) -> None:
    import cv2
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(f"{hw.LOCAL_NAMESPACE}/{out_root.name}", root=out_root)
    src_len = sum(1 for _ in plan)
    assert ds.num_episodes == src_len, (ds.num_episodes, src_len)
    for key in (SCENE, WRIST):
        codec = ds.meta.features[key]["info"]["video.codec"]
        assert codec == "h264", (key, codec)
    tasks = sorted(ds.meta.tasks.index) if hasattr(ds.meta.tasks, "index") else ds.meta.tasks
    print(f"   {out_root.name}: {ds.num_episodes} episodes, {ds.num_frames} frames, fps {ds.meta.fps}, "
          f"codec h264, tasks {list(tasks)}")
    want = {p["task"] for p in plan}
    assert set(tasks) == want, (tasks, want)
    samples_dir.mkdir(parents=True, exist_ok=True)
    eps = ds.meta.episodes
    picks = np.linspace(0, ds.num_episodes - 1, 5).round().astype(int)
    for k in picks:
        a, b = int(eps["dataset_from_index"][k]), int(eps["dataset_to_index"][k])
        for name, idx in (("first", a), ("mid", (a + b) // 2)):
            item = ds[idx]
            img = (item[SCENE].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            cv2.imwrite(str(samples_dir / f"ep{k:03d}_{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        assert item["task"] == plan[k]["task"], (k, item["task"], plan[k]["task"])
    print(f"   samples: {samples_dir}/ (episodes {picks.tolist()}, first and middle frame)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--mode", choices=["marked", "e2e"], default="marked")
    ap.add_argument("--jitter-px", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--max-episodes", type=int, default=None, help="only the first N (for a quick test)")
    ap.add_argument("--datasets-dir", type=Path, default=hw.DATASETS)
    ap.add_argument("--out-dir", type=Path, default=None, help="where to write (default: --datasets-dir)")
    ap.add_argument("--out-name", default=None, help="default vp_b<N>_marked / vp_b<N>_e2e")
    ap.add_argument("--labels", type=Path, default=None, help="default vpsort/labels/b<N>_targets.csv")
    args = ap.parse_args()

    src_root = args.datasets_dir / f"vp_b{args.batch}"
    out_name = args.out_name or f"vp_b{args.batch}_{args.mode}"
    out_root = (args.out_dir or args.datasets_dir) / out_name
    if out_root.exists():
        raise SystemExit(f"{out_root} exists; it is never overwritten. Choose --out-name or delete it yourself.")
    from lerobot.datasets import LeRobotDatasetMetadata

    n_eps = LeRobotDatasetMetadata(f"{hw.LOCAL_NAMESPACE}/{src_root.name}", root=src_root).total_episodes
    labels = args.labels or hw.PROJECT / "labels" / f"b{args.batch}_targets.csv"
    plan = episode_plan(args.mode, args.batch, n_eps, labels, args.jitter_px, args.seed)
    if args.max_episodes:
        plan = plan[: args.max_episodes]
    print(f"{src_root.name} -> {out_name}: {len(plan)} of {n_eps} episodes, mode {args.mode}"
          + (f", marker jitter up to {args.jitter_px:g} px" if args.mode == "marked" else ""))
    logs = hw.PROJECT / "logs" if args.out_dir is None else out_root.parent / "logs"
    log = logs / f"{out_name}_markers.csv" if args.mode == "marked" else None
    try:
        write(src_root, out_root, plan, log)
    except BaseException:
        print(f"\nFAILED - the partial output {out_root} is incomplete; delete it before rerunning.")
        raise
    verify(out_root, plan, logs / f"{out_name}_samples")
    if args.mode == "marked":  # keep the marker style next to the data it was drawn with
        shutil.copy(hw.PROJECT / "config" / "marker.json", out_root / "meta" / "vpsort_marker.json")


if __name__ == "__main__":
    main()
