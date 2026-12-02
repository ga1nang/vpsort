"""Phase 2 tests: marker drawing, target detection, label file.  Run with the Phase 1 command."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

VPSORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VPSORT))
sys.path.insert(0, str(VPSORT / "tools"))

import segment  # noqa: E402
from label_targets import read_labels, write_labels  # noqa: E402
from markers import draw_marker, marker_style  # noqa: E402


def test_draw_marker_style_and_purity():
    s = marker_style()
    frame = np.full((480, 640, 3), 120, np.uint8)
    out = draw_marker(frame, 300, 200)
    assert (frame == 120).all(), "input frame must not be modified"
    assert out.shape == frame.shape and out.dtype == np.uint8
    color = np.array(s["color_rgb"])
    r = s["ring_radius"]
    assert (out[200, 300 + r] == color).all()  # on the ring
    assert (out[200, 300] == color).all()  # centre dot
    assert (out[200, 300 + r // 2] == 120).all()  # between dot and ring: untouched
    assert (out[200, 300 + r + 6] == 120).all()  # outside the ring: untouched


def test_draw_marker_rejects_bad_input_and_handles_border():
    with pytest.raises(ValueError):
        draw_marker(np.zeros((480, 640), np.uint8), 10, 10)
    with pytest.raises(ValueError):
        draw_marker(np.zeros((480, 640, 3), np.float32), 10, 10)
    draw_marker(np.zeros((480, 640, 3), np.uint8), 2, 478)  # near the corner: no error


def _scene(items: list[tuple[int, int, tuple[int, int, int]]]) -> np.ndarray:
    """A light-brown mat (BGR like the real one) with square items; a grey 'arm' at the bottom."""
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = (86, 155, 206)
    rng = np.random.default_rng(0)
    img = np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    cv2.rectangle(img, (380, 300), (480, 479), (230, 235, 235), -1)  # arm from the bottom
    for x, y, c in items:
        cv2.rectangle(img, (x - 20, y - 15), (x + 20, y + 15), c, -1)
    return img


def test_detect_target_finds_the_vanished_item():
    poly = segment.load_mat_polygon()
    ref = _scene([])
    a, b = (300, 150, (200, 60, 200)), (520, 200, (40, 200, 230))  # purple bag, yellow sponge
    first, last = _scene([a, b]), _scene([b])  # a was picked
    det = segment.detect_target(first, last, ref, poly)
    assert det.flag == "ok", det
    assert abs(det.best.cx - 300) <= 3 and abs(det.best.cy - 150) <= 3
    x, y, w, h = det.best.bbox
    assert 35 <= w <= 45 and 25 <= h <= 35


def test_detect_target_flags_nothing_vanished_and_two_vanished():
    poly = segment.load_mat_polygon()
    ref = _scene([])
    a, b = (300, 150, (200, 60, 200)), (520, 200, (40, 200, 230))
    assert segment.detect_target(_scene([a, b]), _scene([a, b]), ref, poly).flag == "none"
    assert segment.detect_target(_scene([a, b]), _scene([]), ref, poly).flag == "ambiguous"


def test_labels_roundtrip(tmp_path):
    p = tmp_path / "b1_targets.csv"
    write_labels(p, {3: {"episode_index": 3, "target_cx": 10, "target_cy": 20, "source": "click"},
                     1: {"episode_index": 1, "source": "skip"}})  # fmt: skip
    got = read_labels(p)
    assert list(got) == [1, 3] and got[3]["target_cx"] == "10" and got[1]["source"] == "skip"
    assert not p.with_suffix(".tmp").exists()
