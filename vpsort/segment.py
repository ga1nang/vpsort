"""Find the picked item from an episode's first and last scene frame plus the scene's empty-mat photo.

Shared by tools/label_targets.py (training labels) and, later, router/detect.py (run time).
The scene camera is fixed and the arm is at home in the first and last frame, so the target is the region that
  - differs from the empty mat in the FIRST frame (an item was there),
  - differs between the first and the LAST frame (it is gone), and
  - looks like the empty mat again in the last frame (nothing else lies there now).
Only the mat area (config/mat_region.json, without the bins) is searched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parent
MAT_REGION_FILE = PROJECT / "config" / "mat_region.json"

DIFF_THRESHOLD = 22.0  # colour distance (Lab, 0-~200) above which a pixel counts as "different"
MIN_AREA = 120  # px; smaller vanished blobs are noise (smallest items, e.g. the eraser, are ~1500 px)
AMBIGUOUS_RATIO = 0.35  # a second vanished blob at least this big (relative) makes the result ambiguous


def load_mat_polygon(path: Path = MAT_REGION_FILE) -> np.ndarray:
    return np.array(json.loads(path.read_text())["polygon"], dtype=np.int32)


def mat_mask(shape: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [polygon], 1)
    return m.astype(bool)


def _lab(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    d[..., 0] *= 0.5  # lightness counts half: shadows and small brightness drifts are not items
    return np.sqrt((d**2).sum(-1))


@dataclass
class Blob:
    cx: int
    cy: int
    area: int
    bbox: tuple[int, int, int, int]  # x, y, w, h
    touches_arm: bool = False


@dataclass
class Detection:
    blobs: list[Blob] = field(default_factory=list)  # vanished regions, largest first
    flag: str = "ok"  # ok | none | ambiguous | edge

    @property
    def best(self) -> Blob | None:
        return self.blobs[0] if self.blobs else None


ARM_SEED_BOX = (slice(400, 480), slice(300, 520))  # rows, cols: the arm's base at the bottom of the scene image
ARM_SAT_FRACTION = 0.7  # arm = less saturated than 70 % of the mat's saturation (white arm looks yellowish in daylight)
ARM_MIN_VAL = 60  # ... or dark (black motors)


def mat_saturation(ref_bgr: np.ndarray, polygon: np.ndarray) -> float:
    """Median saturation of the empty mat (light brown): ~148 in daylight, ~102 at night."""
    hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)
    return float(np.median(hsv[..., 1][mat_mask(ref_bgr.shape[:2], polygon)]))


def arm_mask(img_bgr: np.ndarray, mat_sat: float, grow: int = 9) -> np.ndarray:
    """The arm: the connected white/grey/black region that grows from its base at the bottom of the image.
    Coloured items are not part of it; a white or grey item touching the gripper may be merged into it."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    low = ((hsv[..., 1] < ARM_SAT_FRACTION * mat_sat) | (hsv[..., 2] < ARM_MIN_VAL)).astype(np.uint8)
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # bridge the red cables
    n, lab = cv2.connectedComponents(low)
    seeds = [i for i in np.unique(lab[ARM_SEED_BOX]) if i != 0]
    m = np.isin(lab, seeds).astype(np.uint8)
    return cv2.dilate(m, np.ones((grow, grow), np.uint8)).astype(bool)


def search_region(first: np.ndarray, last: np.ndarray, ref: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Mat area minus the arm (in the first and the last frame)."""
    sat = mat_saturation(ref, polygon)
    return mat_mask(first.shape[:2], polygon) & ~arm_mask(first, sat) & ~arm_mask(last, sat)


def vanished_mask(first: np.ndarray, last: np.ndarray, ref: np.ndarray, region: np.ndarray) -> np.ndarray:
    """region: from search_region()."""
    f, l, r = _lab(first), _lab(last), _lab(ref)
    m = (_dist(f, r) > DIFF_THRESHOLD) & (_dist(f, l) > DIFF_THRESHOLD) & (_dist(l, r) < DIFF_THRESHOLD) & region
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


MERGE_GAP = 10  # px; vanished pieces closer than this are one item (a cable ring splits into arcs)
ARM_TOUCH = 8  # px; a region this close to the arm is probably a slightly moved arm, not an item


def detect_target(first: np.ndarray, last: np.ndarray, ref: np.ndarray, polygon: np.ndarray) -> Detection:
    """first/last/ref: BGR uint8 images of the same size. Regions away from the arm rank first, then by size."""
    mat = mat_mask(first.shape[:2], polygon)
    region = search_region(first, last, ref, polygon)
    m = vanished_mask(first, last, ref, region)
    groups = cv2.connectedComponents(cv2.dilate(m, np.ones((2 * MERGE_GAP + 1,) * 2, np.uint8)), connectivity=8)[1]
    near_arm = cv2.dilate((mat & ~region).astype(np.uint8), np.ones((2 * ARM_TOUCH + 1,) * 2, np.uint8)).astype(bool)
    blobs = []
    for g in np.unique(groups[m > 0]):
        ys, xs = np.nonzero((groups == g) & (m > 0))
        if len(xs) < MIN_AREA:
            continue
        x0, y0 = int(xs.min()), int(ys.min())
        blobs.append(Blob(int(round(xs.mean())), int(round(ys.mean())), len(xs),
                          (x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1),
                          bool(near_arm[ys, xs].any())))  # fmt: skip
    blobs.sort(key=lambda b: (b.touches_arm, -b.area))
    det = Detection(blobs)
    free = [b for b in blobs if not b.touches_arm]
    if not blobs:
        det.flag = "none"
    elif len(free) > 1 and free[1].area >= AMBIGUOUS_RATIO * free[0].area:
        det.flag = "ambiguous"
    elif not free and len(blobs) > 1 and blobs[1].area >= AMBIGUOUS_RATIO * blobs[0].area:
        det.flag = "ambiguous"
    else:
        inner = cv2.erode(mat.astype(np.uint8), np.ones((15, 15), np.uint8))
        if blobs[0].touches_arm or not inner[blobs[0].cy, blobs[0].cx]:
            det.flag = "edge"  # next to the arm or at the mat border
    return det
