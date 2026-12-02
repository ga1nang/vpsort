"""Scene colour check vs the training photos (camera_check.colour_check). Uses the real empty-mat photos in
labels/refs; no camera needed.  Run:  ../.venv/bin/python -m pytest vpsort/tests -c vpsort/pytest.ini"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

VPSORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VPSORT))
sys.path.insert(0, str(VPSORT / "tools"))

import camera_check as cc  # noqa: E402

REFS = VPSORT / "labels" / "refs"
WARM = REFS / "vp_b3" / "b3-s19.png"  # the look of 342 of the 360 training episodes
BLUE = REFS / "vp_b1" / "b1-s00.png"  # one of the 18 blue episodes (camera did not apply its white balance)

pytestmark = pytest.mark.skipif(not WARM.exists() or not BLUE.exists(), reason="empty-mat photos not present")


def test_training_look_passes():
    ok, now, ref, diff = cc.colour_check(cv2.imread(str(WARM)))
    assert ok, cc.colour_text(now, ref, diff)


def test_blue_look_fails():
    ok, *_ = cc.colour_check(cv2.imread(str(BLUE)))
    assert not ok


def test_darker_image_fails():
    dark = (cv2.imread(str(WARM)).astype(np.float32) * 0.8).astype(np.uint8)  # e.g. gain reset to 0
    ok, *_ = cc.colour_check(dark)
    assert not ok


def test_reference_is_the_warm_majority():
    ref = cc.ref_colour()
    assert 0.35 < ref[0] / ref[2] < 0.48  # blue/red of the training look (~0.41), not pulled to the blue photos
