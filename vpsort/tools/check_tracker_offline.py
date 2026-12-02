"""Recorded episodes with the tracker on disk: freeze at the real grasp, no un-freeze or marker drift after it.

Demos contain clean grasps, so every un-freeze here is a false one (the lifted item seen as 'still there').
Usage (repo root): ../.venv/bin/python vpsort/tools/check_tracker_offline.py [every_nth_episode]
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
from marker_track import MarkerTracker  # noqa: E402

STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def frames(video, t0, n):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    out = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


res = []
for b in (1, 2, 3):
    root = REPO / f"datasets/vp_b{b}"
    eps = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(root / "meta/episodes/*/*.parquet"))))
    data = pd.concat(pd.read_parquet(p) for p in sorted(glob.glob(str(root / "data/*/*.parquet"))))
    labels = {int(r["episode_index"]): r for r in csv.DictReader(open(REPO / f"vpsort/labels/b{b}_targets.csv"))}
    for _, e in eps.iloc[::STEP].iterrows():
        ei = int(e["episode_index"])
        lab = labels.get(ei)
        if not lab or not lab["target_cx"]:
            continue
        pt = (float(lab["target_cx"]), float(lab["target_cy"]))
        d = data[data.episode_index == ei].sort_values("frame_index")
        grip = np.stack(d["observation.state"].to_numpy())[:, 5]
        k = "videos/observation.images.scene/"
        v = root / "videos/observation.images.scene" / f"chunk-{int(e[k + 'chunk_index']):03d}" / f"file-{int(e[k + 'file_index']):03d}.mp4"
        imgs = frames(str(v), float(e[k + "from_timestamp"]), len(d))
        tr = MarkerTracker(imgs[0], pt)
        first_freeze, p_at_freeze = None, None
        for i, (im, g) in enumerate(zip(imgs, grip)):
            p = tr.update(im, float(g))
            if tr.freezes and first_freeze is None:
                first_freeze, p_at_freeze = i, p
        drift = float(np.hypot(p[0] - p_at_freeze[0], p[1] - p_at_freeze[1])) if p_at_freeze else None
        res.append((b, ei, lab["target_item"], first_freeze, tr.freezes, tr.unfreezes, tr.final, drift))
        print(res[-1], flush=True)

n = len(res)
print(f"\n{n} episodes: froze {sum(r[3] is not None for r in res)}, any un-freeze {sum(r[5] > 0 for r in res)}, "
      f"final {sum(bool(r[6]) for r in res)}, drift after first freeze > 5 px {sum((r[7] or 0) > 5 for r in res)}")
