"""Offline: is the target still on the mat? Positives = frame 5 (untouched), negatives = last frame (placed).

Compares locate()'s template score with a colour check (pixels of the clicked item's blob that still differ from
the mat colour). Usage (repo root): ../.venv/bin/python vpsort/tools/check_presence_offline.py [every_nth_episode]
"""

import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "vpsort"), str(REPO / "vpsort/tools")]
import marker_track as mt  # noqa: E402

STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def frame_at(video, t):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


pos, neg = [], []
for b in (1, 2, 3):
    root = REPO / f"datasets/vp_b{b}"
    eps = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet"))))
    labels = {int(r["episode_index"]): r for r in csv.DictReader(open(REPO / f"vpsort/labels/b{b}_targets.csv"))}
    for _, e in eps.iloc[::STEP].iterrows():
        ei = int(e["episode_index"])
        lab = labels.get(ei)
        if not lab or not lab["target_cx"]:
            continue
        pt = (float(lab["target_cx"]), float(lab["target_cy"]))
        k = "videos/observation.images.scene/"
        v = str(root / "videos/observation.images.scene" / f"chunk-{int(e[k + 'chunk_index']):03d}"
                / f"file-{int(e[k + 'file_index']):03d}.mp4")
        t0, t1 = float(e[k + "from_timestamp"]), float(e[k + "to_timestamp"])
        first, early, last = frame_at(v, t0), frame_at(v, t0 + 5 / 30), frame_at(v, t1 - 3 / 30)
        tr = mt.MarkerTracker(first, pt)
        for img, out in ((early, pos), (last, neg)):
            x, y, s = mt.locate(img, tr)
            _, _, present, f = tr.target_present(img)
            out.append((b, ei, lab["target_item"], round(s, 3), round(f, 2), present, tr.item_area))

for name, rows in (("still there (frame 5)", pos), ("placed (last frame)", neg)):
    s = np.array([r[3] for r in rows]); f = np.array([r[4] for r in rows])
    print(f"{name}: n={len(rows)} score min/med/max {s.min():.2f}/{np.median(s):.2f}/{s.max():.2f}"
          f"  presence min/med/max {np.nanmin(f) if len(f) else 0:.2f}/{np.nanmedian(f):.2f}/{np.nanmax(f):.2f}")
print("placed but score >= 0.6 (old: 'still there'):", sum(r[3] >= 0.6 for r in neg), "of", len(neg))
print("NEW: placed called present:", sum(r[5] for r in neg), "| still-there called gone:", sum(not r[5] for r in pos), "of", len(pos))
print("worst placed:", [r for r in neg if r[5]])
print("worst still-there:", [r for r in pos if not r[5]])
