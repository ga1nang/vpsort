"""The single shared visual-prompt marker: draw_marker(frame, cx, cy).

Used for the marked training datasets, the label review window and at run time, so the policy always sees the
same marker. Style from config/marker.json: a magenta ring (radius 28 px, 3 px thick) plus a small centre dot.
Frames are RGB uint8 (H, W, 3), 640x480 scene camera images; (cx, cy) is the target's position at episode start.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MARKER_FILE = Path(__file__).resolve().parents[1] / "config" / "marker.json"


@lru_cache(maxsize=1)
def marker_style(path: Path = MARKER_FILE) -> dict:
    return {k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}


def draw_marker(frame: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Return a copy of the RGB frame with the marker centred at (cx, cy). The input is not modified."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"expected an RGB uint8 image (H, W, 3), got {frame.shape} {frame.dtype}")
    s = marker_style()
    out = np.ascontiguousarray(frame).copy()
    c = (int(round(cx)), int(round(cy)))
    color = tuple(int(v) for v in s["color_rgb"])
    cv2.circle(out, c, int(s["ring_radius"]), color, int(s["ring_thickness"]), lineType=cv2.LINE_AA)
    cv2.circle(out, c, int(s["dot_radius"]), color, -1, lineType=cv2.LINE_AA)
    return out
