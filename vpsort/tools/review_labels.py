"""Review the target labels of a batch: automatic checks + contact sheets to look through.

  uv run --no-sync python vpsort/tools/review_labels.py --batch 1

Checks per episode (first/last frame vs the empty-mat photo):
  missing     no label, or skipped (k)
  bare_mat    almost nothing within 20 px of the point in the first frame (a click beside the item?)
              (grey metal, light carton and the hole of the cable ring look like the mat, so this is loose)
  still_there something still lies at the point (8 px) in the last frame (wrong item, or hidden under the arm)
  duplicate   another episode of the same scene is labelled within 20 px (same item labelled twice?)
  off_mat     the point is outside the mat area
Info only: 'moved' = you moved a confident (ok) auto suggestion by more than 20 px.

Output in vpsort/labels/review/vp_b<N>/:
  <scene>.png   the scene's 6 first frames with the marker, item, bin and source; flagged tiles get a red frame
  flagged.png   all flagged episodes of the batch on one sheet (if any)
Fix an episode with: label_targets.py --batch N --episodes 5,17
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402
import segment  # noqa: E402
from label_targets import frame_paths, read_labels  # noqa: E402
from make_schedule import read_schedule  # noqa: E402
from markers import draw_marker  # noqa: E402

R = 8  # px, disk around the point for still_there
R_PRESENT = 20  # px, disk for bare_mat
PRESENT_MIN = 0.1  # fraction of that disk that must differ from the empty mat in the first frame
GONE_MAX = 0.5  # fraction of the disk that may still differ from the empty mat in the last frame
DUP_PX, MOVED_PX = 20, 20
TILE_SCALE = 0.6


def disk(shape, x: int, y: int, r: int = R) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (x, y), r, 1, -1)
    return m.astype(bool)


def check(schedule, labels, frames_dir, refs_dir) -> dict[int, list[str]]:
    polygon = segment.load_mat_polygon()
    flags: dict[int, list[str]] = {}
    for row in schedule:
        ep = row["episode_idx"]
        lab = labels.get(ep, {})
        f = flags.setdefault(ep, [])
        if lab.get("source") not in ("auto", "click"):
            f.append("missing")
            continue
        x, y = int(float(lab["target_cx"])), int(float(lab["target_cy"]))
        fp, lp = frame_paths(frames_dir, ep)
        first, last = cv2.imread(str(fp)), cv2.imread(str(lp))
        ref = cv2.imread(str(refs_dir / f"{row['scene_id']}.png"))
        d = disk(first.shape, x, y)
        lf, ll, lr = segment._lab(first), segment._lab(last), segment._lab(ref)
        present = (segment._dist(lf, lr) > segment.DIFF_THRESHOLD)[disk(first.shape, x, y, R_PRESENT)].mean()
        remains = (segment._dist(ll, lr) > segment.DIFF_THRESHOLD)[d].mean()
        if present < PRESENT_MIN:
            f.append("bare_mat")
        if remains > GONE_MAX:
            f.append("still_there")
        if not segment.mat_mask(first.shape[:2], polygon)[y, x]:
            f.append("off_mat")
    by_scene: dict[str, list[int]] = {}
    for row in schedule:
        by_scene.setdefault(row["scene_id"], []).append(row["episode_idx"])
    for eps in by_scene.values():
        pts = {e: (float(labels[e]["target_cx"]), float(labels[e]["target_cy"])) for e in eps
               if labels.get(e, {}).get("source") in ("auto", "click")}  # fmt: skip
        for a in pts:
            for b in pts:
                if a < b and np.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) < DUP_PX:
                    flags[a].append(f"duplicate:{b}")
                    flags[b].append(f"duplicate:{a}")
    return flags


def moved(lab: dict) -> bool:
    if lab.get("source") != "click" or lab.get("auto_flag") != "ok" or lab.get("auto_cx", "") == "":
        return False
    return np.hypot(float(lab["target_cx"]) - float(lab["auto_cx"]),
                    float(lab["target_cy"]) - float(lab["auto_cy"])) > MOVED_PX  # fmt: skip


def tile(row, lab, problems, frames_dir) -> np.ndarray:
    ep = row["episode_idx"]
    img = cv2.cvtColor(cv2.imread(str(frame_paths(frames_dir, ep)[0])), cv2.COLOR_BGR2RGB)
    if lab.get("source") in ("auto", "click"):
        img = draw_marker(img, float(lab["target_cx"]), float(lab["target_cy"]))
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, None, fx=TILE_SCALE, fy=TILE_SCALE, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    bar = np.full((44, w, 3), 255, np.uint8)
    cv2.putText(bar, f"ep {ep}  {row['target_item']} -> {row['bin']}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 1, cv2.LINE_AA)  # fmt: skip
    note = f"{lab.get('source') or '-'}" + (f"  {' '.join(problems)}" if problems else "")
    cv2.putText(bar, note, (5, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200) if problems else (90, 90, 90), 1,
                cv2.LINE_AA)  # fmt: skip
    t = np.vstack([bar, img])
    cv2.rectangle(t, (0, 0), (w - 1, t.shape[0] - 1), (0, 0, 255) if problems else (200, 200, 200), 4 if problems else 1)
    return t


def grid(tiles: list[np.ndarray], cols: int = 3) -> np.ndarray:
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--dataset", default=None, help="dataset name (default vp_b<N>)")
    args = ap.parse_args()

    name = args.dataset or f"vp_b{args.batch}"
    frames_dir = hw.PROJECT / "labels" / "frames" / name
    refs_dir = hw.PROJECT / "labels" / "refs" / name
    labels_path = hw.PROJECT / "labels" / f"b{args.batch}_targets.csv"
    out_dir = hw.PROJECT / "labels" / "review" / name
    schedule = [r for r in read_schedule(hw.PROJECT / "schedule" / f"batch{args.batch}.csv")
                if frame_paths(frames_dir, r["episode_idx"])[0].exists()]  # fmt: skip
    labels = read_labels(labels_path)
    flags = check(schedule, labels, frames_dir, refs_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    scenes: dict[str, list[dict]] = {}
    for row in schedule:
        scenes.setdefault(row["scene_id"], []).append(row)
    for scene, rows in scenes.items():
        tiles = [tile(r, labels.get(r["episode_idx"], {}), flags[r["episode_idx"]], frames_dir) for r in rows]
        cv2.imwrite(str(out_dir / f"{scene}.png"), grid(tiles))
    bad = [r for r in schedule if flags[r["episode_idx"]]]
    flagged_sheet = out_dir / "flagged.png"
    if bad:
        tiles = [tile(r, labels.get(r["episode_idx"], {}), flags[r["episode_idx"]], frames_dir) for r in bad]
        cv2.imwrite(str(flagged_sheet), grid(tiles, cols=4))
    elif flagged_sheet.exists():
        flagged_sheet.unlink()  # our own output from an earlier run; nothing is flagged now

    src: dict[str, int] = {}
    for r in schedule:
        s = labels.get(r["episode_idx"], {}).get("source") or "missing"
        src[s] = src.get(s, 0) + 1
    print(f"{name}: {len(schedule)} episodes, labels {src}")
    auto_rows = [labels[r["episode_idx"]] for r in schedule
                 if labels.get(r["episode_idx"], {}).get("source") in ("auto", "click")
                 and labels[r["episode_idx"]].get("auto_cx", "") != ""]  # fmt: skip
    if auto_rows:
        err = np.array([np.hypot(float(x["target_cx"]) - float(x["auto_cx"]), float(x["target_cy"]) - float(x["auto_cy"]))
                        for x in auto_rows])  # fmt: skip
        print(f"auto suggestion vs your label: within 20 px {int((err <= 20).sum())}/{len(err)} "
              f"({100 * (err <= 20).mean():.0f} %), median distance {np.median(err):.1f} px")
    mv = [r["episode_idx"] for r in schedule if moved(labels.get(r["episode_idx"], {}))]
    if mv:
        print(f"info: you moved a confident suggestion by > {MOVED_PX} px in episodes {mv}")
    if bad:
        print(f"FLAGGED {len(bad)} episode(s) - look at {flagged_sheet}:")
        for r in bad:
            print(f"  ep {r['episode_idx']:3d} {r['scene_id']} {r['target_item']:14s} {' '.join(flags[r['episode_idx']])}")
        print(f"fix: uv run --no-sync python vpsort/tools/label_targets.py --batch {args.batch} --episodes "
              + ",".join(str(r["episode_idx"]) for r in bad))
    else:
        print("no problems found")
    print(f"contact sheets (one per scene): {out_dir}/")


if __name__ == "__main__":
    main()
