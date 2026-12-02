"""Marker tracking / progress check (no robot).  Run:  ../.venv/bin/python -m pytest vpsort/tests -c vpsort/pytest.ini"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

VPSORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VPSORT))
sys.path.insert(0, str(VPSORT / "tools"))

from marker_track import MarkerTracker, ProgressMonitor, TrackerConfig, locate  # noqa: E402

MAT = np.array([200, 155, 85], np.uint8)  # light-brown mat, RGB
RNG = np.random.default_rng(0)
ITEM = RNG.integers(0, 255, (44, 44, 3), dtype=np.uint8)  # textured, saturated "item"
ITEM[..., 0] = np.maximum(ITEM[..., 0], 120)  # keep it bright/colourful (not arm-like)


def scene(cx: int, cy: int, arm_to: tuple[int, int] | None = None) -> np.ndarray:
    img = np.empty((480, 640, 3), np.uint8)
    img[:] = MAT
    img += RNG.integers(0, 4, img.shape, dtype=np.uint8)  # sensor noise
    img[cy - 22 : cy + 22, cx - 22 : cx + 22] = ITEM
    if arm_to is not None:  # a white "arm" from its base (bottom centre) up to arm_to
        x, y = arm_to
        img[y - 30 : 480, x - 25 : x + 25] = 235
        img[440:480, 300:520] = 235
    return img


def test_follows_a_pushed_item():
    tr = MarkerTracker(scene(300, 250), (300, 250), TrackerConfig(every=1))
    for i in range(1, 6):  # pushed 8 px right per frame
        p = tr.update(scene(300 + 8 * i, 250), gripper=20.0)
    assert p == pytest.approx((340, 250), abs=2)
    assert len(tr.moves) == 5 and tr.visible


def test_ignores_moves_larger_than_radius_and_low_scores():
    tr = MarkerTracker(scene(300, 250), (300, 250), TrackerConfig(every=1, radius=20))
    assert tr.update(scene(380, 250)) == (300, 250)  # jumped 80 px: outside the search radius
    assert not tr.visible


def test_freezes_once_the_gripper_closes():
    tr = MarkerTracker(scene(300, 250), (300, 250), TrackerConfig(every=1))
    tr.update(scene(300, 250), gripper=1.4)
    tr.update(scene(300, 250), gripper=27.0)  # opened
    tr.update(scene(300, 250), gripper=23.0)  # closing on a thick item: only 4 below the peak
    assert tr.frozen
    assert tr.update(scene(330, 250), gripper=23.0) == (300, 250)  # item lifted/moved: marker stays


def test_unfreezes_when_a_close_was_not_a_grasp():
    """Gripper closes in the air and re-opens, item still on the mat: track again and follow a later push."""
    tr = MarkerTracker(scene(300, 250), (300, 250), TrackerConfig(every=1))
    for g in (1.4, 27.0, 20.0):  # open, then close (no item in it)
        tr.update(scene(300, 250), gripper=g)
    assert tr.frozen and tr.freezes == 1
    tr.update(scene(300, 250), gripper=27.0)  # re-opens: item still there
    assert not tr.frozen and tr.unfreezes == 1
    for i in range(1, 6):
        p = tr.update(scene(300 + 8 * i, 250), gripper=27.0)
    assert p == pytest.approx((340, 250), abs=2)


def test_stays_frozen_after_a_real_grasp():
    """Item leaves with the gripper; on release (re-open) it is gone from the mat: frozen for good."""
    tr = MarkerTracker(scene(300, 250), (300, 250), TrackerConfig(every=1))
    for g in (1.4, 27.0, 20.0):
        tr.update(scene(300, 250), gripper=g)
    empty = np.full((480, 640, 3), MAT, np.uint8)
    tr.update(empty, gripper=27.0)  # released over the bin
    assert tr.frozen and tr.final and tr.unfreezes == 0
    assert tr.update(scene(330, 250), gripper=1.4) == (300, 250)  # never moves again


def test_holds_while_the_arm_covers_the_patch():
    tr = MarkerTracker(scene(300, 250), (300, 250), TrackerConfig(every=1))
    img = scene(310, 250, arm_to=(305, 240))
    assert tr.arm_overlap(img, 300, 250) > tr.cfg.max_arm_overlap
    assert tr.update(img) == (300, 250)


def test_locate_after_the_attempt():
    tr = MarkerTracker(scene(300, 250), (300, 250))
    x, y, score = locate(scene(380, 300), tr)  # pushed ~94 px while the marker was frozen/held
    assert (x, y) == pytest.approx((380, 300), abs=2) and score > 0.9
    *_, gone = locate(np.full((480, 640, 3), MAT, np.uint8), tr)
    assert gone < tr.cfg.min_score


def test_target_present_colour_check():
    tr = MarkerTracker(scene(300, 250), (300, 250))
    assert tr.item_area > 1000
    assert tr.target_present(scene(300, 250))[2]  # untouched
    x, y, present, _ = tr.target_present(scene(340, 270))  # pushed 45 px: found at the new place
    assert present and (x, y) == pytest.approx((340, 270), abs=2)
    empty = np.full((480, 640, 3), MAT, np.uint8)
    assert not tr.target_present(empty)[2]  # placed in the bin
    other = empty.copy()
    other[60:120, 560:620] = 30  # something dark far away (bin edge, another item): not the target
    assert not tr.target_present(other)[2]


def _obs(q):
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    return {f"{n}.pos": v for n, v in zip(names, q, strict=True)}


def test_progress_monitor_out_and_back():
    m = ProgressMonitor(fps=30)
    home = np.array([52.0, -102.0, 96.0, 58.0, 0.0])
    assert not any(m.update(_obs(home)) for _ in range(60))  # waiting at home is not "back"
    assert not any(m.update(_obs(home + [60, 30, -40, 10, 0])) for _ in range(20))  # out
    done = [m.update(_obs(home + [3, 2, 1, 0, 0])) for _ in range(31)]  # back, 1 s
    assert done[-1] and not done[0]


def test_attempt_stops_early_with_reason(monkeypatch):
    import test_policy as tp

    kills = []
    monkeypatch.setattr(tp.os, "kill", lambda pid, sig: kills.append(sig))
    tr = MarkerTracker(scene(300, 250), (300, 250), TrackerConfig(every=1))
    att = tp.Attempt(tr, (300, 250), track=True, early_stop=True)
    home = np.array([52.0, -102.0, 96.0, 58.0, 0.0])
    traj = [home] * 5 + [home + [70, 0, 0, 0, 0]] * 10 + [home] * 31
    for q in traj:
        obs = {**_obs(q), "gripper.pos": 1.4, "scene": scene(300, 250), "wrist": np.zeros((480, 640, 3), np.uint8)}
        out = att.on_observation(obs)
    assert att.stop_reason == "no_progress" and len(kills) == 1  # target still under the marker
    assert out["scene"][250, 300].tolist() == [255, 0, 255]  # marker drawn on the frame the policy sees
