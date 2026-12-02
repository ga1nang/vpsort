"""Check a recorded batch against its schedule. Exits 1 if anything needs attention.

Checks: episode count vs schedule, sidecar == dataset (index, row, frames), schedule alignment,
task string, camera keys + H.264, and per-episode frame rate / repeated frames / timeouts.

Usage: uv run --no-sync python vpsort/tools/check_batch.py --batch 1 [--dataset vp_test]
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402
from make_schedule import read_schedule  # noqa: E402
from record_batch import read_sidecar, sidecar_path  # noqa: E402

# ~4 % repeats is normal: camera and control loop both run at 30 Hz without sync, so a read sometimes
# lands just before a new frame (measured 3.8 % with the camera alone). Flag only clearly higher rates.
MIN_FPS, MAX_DUP_PCT, MIN_DURATION_S = 29.0, 20.0, 3.0


def check(schedule: list[dict], root: Path, side: Path) -> tuple[list[str], list[str]]:
    import pandas as pd

    problems, warnings = [], []
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        return [f"no dataset at {root}"], []
    info = json.loads(info_path.read_text())
    n = info["total_episodes"]
    if info["fps"] != hw.FPS:
        problems.append(f"dataset fps {info['fps']} != {hw.FPS}")
    for cam in hw.CAMERA_PATHS:
        feat = info["features"].get(f"observation.images.{cam}")
        if feat is None:
            problems.append(f"missing camera key observation.images.{cam}")
        elif n and feat.get("info", {}).get("video.codec") != hw.VIDEO_CODEC:
            problems.append(f"{cam}: codec {feat.get('info', {}).get('video.codec')} != {hw.VIDEO_CODEC}")
        elif feat.get("shape", [0, 0])[:2] != [hw.HEIGHT, hw.WIDTH]:
            problems.append(f"{cam}: shape {feat.get('shape')}")

    lengths, tasks = {}, {}
    files = sorted(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet")))
    if files:
        ep = pd.concat(pd.read_parquet(f, columns=["episode_index", "length", "tasks"]) for f in files)
        lengths = dict(zip(ep["episode_index"], ep["length"], strict=True))
        tasks = {int(i): list(t) for i, t in zip(ep["episode_index"], ep["tasks"], strict=True)}
    bad_tasks = [i for i, t in tasks.items() if t != [hw.RECORD_TASK]]
    if bad_tasks:
        problems.append(f"episodes with an unexpected task string: {bad_tasks[:10]}")

    rows = read_sidecar(side)
    if len(rows) != n:
        problems.append(f"sidecar {side} has {len(rows)} rows, dataset has {n} episodes")
    if n > len(schedule):
        problems.append(f"dataset has more episodes ({n}) than the schedule ({len(schedule)})")
    for i, s in enumerate(rows):
        r = schedule[i] if i < len(schedule) else None
        tag = f"ep {i}"
        if r is None or int(s["episode_index"]) != i or int(s["schedule_row"]) != r["episode_idx"]:
            problems.append(f"{tag}: sidecar index/row {s['episode_index']}/{s['schedule_row']} != {i}")
            continue
        if (s["scene_id"], s["target_item"], s["bin"]) != (r["scene_id"], r["target_item"], r["bin"]):
            problems.append(f"{tag}: sidecar {s['scene_id']}/{s['target_item']}/{s['bin']} != schedule")
        if s["status"] == "recovered":
            warnings.append(f"{tag}: sidecar row rebuilt after a crash (no timing stats)")
            continue
        if i in lengths and int(s["frames"]) != int(lengths[i]):
            problems.append(f"{tag}: {s['frames']} frames logged, dataset has {lengths[i]}")
        fps, dur = float(s["fps_effective"]), float(s["duration_s"])
        if fps < MIN_FPS:
            warnings.append(f"{tag}: {fps:.1f} fps (< {MIN_FPS})")
        for cam in hw.CAMERA_PATHS:
            d = float(s[f"dup_{cam}_pct"])
            if d > MAX_DUP_PCT:
                warnings.append(f"{tag}: {cam} camera repeated {d:.1f}% of frames (dropped frames)")
        if s["timeout"] == "true":
            warnings.append(f"{tag}: hit the time limit ({dur:.1f} s) - did the pick finish?")
        if dur < MIN_DURATION_S:
            warnings.append(f"{tag}: only {dur:.1f} s long")
    return problems, warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--schedule", type=Path, default=None)
    ap.add_argument("--datasets-dir", type=Path, default=None)
    ap.add_argument("--sidecar", type=Path, default=None)
    args = ap.parse_args()

    schedule = read_schedule(args.schedule or hw.PROJECT / "schedule" / f"batch{args.batch}.csv")
    name = args.dataset or f"vp_b{args.batch}"
    root = (args.datasets_dir or hw.DATASETS) / name
    side = args.sidecar or sidecar_path(name)
    problems, warnings = check(schedule, root, side)

    rows = read_sidecar(side)
    done = len(rows)
    print(f"{root}: {done}/{len(schedule)} schedule rows recorded; next row {done}"
          + (f" ({schedule[done]['scene_id']}, pick {schedule[done]['pick_order']}: "
             f"{schedule[done]['target_item']} -> {schedule[done]['bin']})" if done < len(schedule) else ""))
    if rows:
        fps = [float(r["fps_effective"]) for r in rows if r["status"] == "ok"]
        dur = [float(r["duration_s"]) for r in rows if r["status"] == "ok"]
        if fps:
            print(f"fps min/mean {min(fps):.1f}/{sum(fps) / len(fps):.1f} | duration min/mean/max "
                  f"{min(dur):.1f}/{sum(dur) / len(dur):.1f}/{max(dur):.1f} s")
    for w in warnings:
        print("WARN ", w)
    for p in problems:
        print("ERROR", p)
    print("OK" if not problems and not warnings else f"{len(problems)} error(s), {len(warnings)} warning(s)")
    sys.exit(1 if problems or warnings else 0)


if __name__ == "__main__":
    main()
