"""Merge the per-batch training datasets and package them for Colab (sources are only read).

  uv run --no-sync python vpsort/tools/build_splits.py            # merge + splits + summary + zips
  uv run --no-sync python vpsort/tools/build_splits.py --no-zip   # without the upload zips

datasets/vp_b{1,2,3}_marked -> datasets/vp_marked_360   (batch order b1, b2, b3)
datasets/vp_b{1,2,3}_e2e    -> datasets/vp_e2e_360

Each merged dataset gets meta/vpsort_splits.json:
  {"all": {...}, "white": {...}, "black": {...}, "source": [[batch, source_episode], ...]}
  where every split is {"episodes": [...], "frames": N, "n": len(episodes)} and white/black follow each
  episode's task string ("... white bin" / "... black bin"; e2e episodes use the schedule's commanded bin).
The Colab notebooks train ACT/Diffusion-White/Black on `--dataset.episodes` from this file.

Upload zips (datasets/upload/): vp_marked_360.zip, vp_e2e_360.zip (stored, not compressed: the videos are
already H.264) and vpsort_colab.zip (vpsort/colab, vpsort/patches, tools/check_smolvla_dtype.py).
A summary is printed and written to vpsort/logs/build_splits.txt.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402
from make_marked_dataset import episode_plan  # noqa: E402

BATCHES = (1, 2, 3)
OUTPUTS = {"marked": "vp_marked_360", "e2e": "vp_e2e_360"}
SCENE, WRIST = "observation.images.scene", "observation.images.wrist"


def bin_of_task(task: str) -> str | None:
    for b in ("white", "black"):
        if task.endswith(f"{b} bin"):
            return b
    return None


def source_map(mode: str) -> list[tuple[int, int, str]]:
    """(batch, source episode, commanded bin) for every merged episode, in merge order."""
    from lerobot.datasets import LeRobotDatasetMetadata

    out = []
    for b in BATCHES:
        n = LeRobotDatasetMetadata(f"{hw.LOCAL_NAMESPACE}/vp_b{b}", root=hw.DATASETS / f"vp_b{b}").total_episodes
        labels = hw.PROJECT / "labels" / f"b{b}_targets.csv"
        out += [(b, p["src"], p["row"]["bin"]) for p in episode_plan(mode, b, n, labels, 0.0, 2027)]
    return out


def merge(mode: str) -> Path:
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import merge_datasets

    out = hw.DATASETS / OUTPUTS[mode]
    if out.exists():
        print(f"{out.name} exists; reusing it (delete it yourself to rebuild)")
        return out
    parts = []
    for b in BATCHES:
        root = hw.DATASETS / f"vp_b{b}_{mode}"
        if not (root / "meta" / "info.json").exists():
            raise SystemExit(f"{root} missing: run make_marked_dataset.py --batch {b}"
                             + (" --mode e2e" if mode == "e2e" else " --jitter-px 8"))  # fmt: skip
        parts.append(LeRobotDataset(f"{hw.LOCAL_NAMESPACE}/{root.name}", root=root))
    merge_datasets(parts, output_repo_id=f"{hw.LOCAL_NAMESPACE}/{out.name}", output_dir=out)
    return out


def write_splits(root: Path, mode: str) -> dict:
    from lerobot.datasets import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(f"{hw.LOCAL_NAMESPACE}/{root.name}", root=root)
    eps = meta.episodes
    tasks, lengths = eps["tasks"], eps["length"]
    src = source_map(mode)
    if len(src) != meta.total_episodes:
        raise SystemExit(f"{root.name}: {meta.total_episodes} episodes but the plans give {len(src)}")
    splits: dict = {"all": list(range(meta.total_episodes)), "white": [], "black": []}
    for i, (t, (_, _, sched_bin)) in enumerate(zip(tasks, src, strict=True)):
        b = bin_of_task(t[0]) if mode == "marked" else sched_bin
        if mode == "marked" and b != sched_bin:
            raise SystemExit(f"{root.name} episode {i}: task says {b}, schedule says {sched_bin}")
        splits[b].append(i)
    out = {k: {"episodes": v, "n": len(v), "frames": int(sum(lengths[i] for i in v))} for k, v in splits.items()}
    out["source"] = [[b, e] for b, e, _ in src]
    (root / "meta" / "vpsort_splits.json").write_text(json.dumps(out))
    return out


def summary(root: Path, splits: dict) -> str:
    from lerobot.datasets import LeRobotDatasetMetadata

    m = LeRobotDatasetMetadata(f"{hw.LOCAL_NAMESPACE}/{root.name}", root=root)
    feats = m.features
    codecs = {k: feats[k]["info"]["video.codec"] for k in (SCENE, WRIST)}
    tasks = sorted(m.tasks.index) if hasattr(m.tasks, "index") else list(m.tasks)
    size = subprocess.run(["du", "-sh", str(root)], capture_output=True, text=True).stdout.split()[0]
    lines = [f"{root.name}: {m.total_episodes} episodes, {m.total_frames} frames, fps {m.fps}, {size}",
             f"  cameras/codec: {codecs}, state {feats['observation.state']['shape']}, "
             f"action {feats['action']['shape']}",
             f"  tasks: {tasks}"]  # fmt: skip
    for k in ("all", "white", "black"):
        lines.append(f"  {k:5s}: {splits[k]['n']:3d} episodes, {splits[k]['frames']} frames")
    return "\n".join(lines)


def zip_dir(src: Path, dst: Path, arc_root: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(arc_root))
    tmp.replace(dst)
    print(f"  {dst}  ({dst.stat().st_size / 1e9:.2f} GB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    report = []
    for mode in ("marked", "e2e"):
        root = merge(mode)
        splits = write_splits(root, mode)
        if mode == "marked" and splits["white"]["n"] + splits["black"]["n"] != splits["all"]["n"]:
            raise SystemExit("white + black != all")
        report.append(summary(root, splits))
    text = "\n".join(report)
    print(text)
    log = hw.PROJECT / "logs" / "build_splits.txt"
    log.write_text(text + "\n")
    if args.no_zip:
        return
    up = hw.DATASETS / "upload"
    print("zips:")
    for name in OUTPUTS.values():
        zip_dir(hw.DATASETS / name, up / f"{name}.zip", hw.DATASETS)
    code = up / "vpsort_colab.zip"
    with zipfile.ZipFile(code, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for sub in ("colab", "patches"):
            for f in sorted((hw.PROJECT / sub).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".ipynb":
                    z.write(f, f.relative_to(hw.PROJECT))
        z.write(hw.PROJECT / "tools" / "check_smolvla_dtype.py", "tools/check_smolvla_dtype.py")
    print(f"  {code}")
    print(f"upload everything in {up}/ to MyDrive/vpsort/ (plus the notebooks from vpsort/colab/)")


if __name__ == "__main__":
    main()
