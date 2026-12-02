"""Phase 1 tests (no robot needed).  Run:  uv run --no-sync pytest vpsort/tests -c vpsort/pytest.ini"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

VPSORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VPSORT))
sys.path.insert(0, str(VPSORT / "tools"))

import hw  # noqa: E402
from make_schedule import build, read_schedule, validate, write_csv  # noqa: E402

ITEMS = [r["item_id"] for r in hw.read_items()]


@pytest.mark.parametrize("n_per_scene", [6, 3])
def test_schedule_hard_constraints(n_per_scene):
    batches = build(ITEMS, n_per_scene, 2, seed=2027)
    for rows in batches:
        validate(rows, ITEMS, n_per_scene)  # raises on any violation
        assert len(rows) == 120
    total = Counter((r["target_item"], r["bin"]) for rows in batches for r in rows)
    assert all(total[(it, b)] == 10 for it in ITEMS for b in ("white", "black"))


def test_schedule_is_deterministic(tmp_path):
    a = build(ITEMS, 6, 2, seed=7)
    b = build(ITEMS, 6, 2, seed=7)
    write_csv(a[0], tmp_path / "a.csv")
    write_csv(b[0], tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_text() == (tmp_path / "b.csv").read_text()
    rows = read_schedule(tmp_path / "a.csv")
    assert rows[0]["episode_idx"] == 0 and rows[0]["pick_order"] == 1
    # items_on_mat shrinks by one per pick and always contains the target
    for r in rows:
        on_mat = r["items_on_mat"].split(";")
        assert r["target_item"] in on_mat and len(on_mat) == 7 - r["pick_order"]


def test_repeated_frame_detector():
    from fakes import FakeRobot
    from record_batch import ObsTap

    robot = FakeRobot(repeat_every=4)
    robot.connect()
    tap = ObsTap(robot, hw.CAMERA_PATHS)
    for _ in range(40):
        robot.get_observation()
    assert tap.frames == 40
    assert all(tap.dups[c] == 10 for c in hw.CAMERA_PATHS), tap.dups


def test_motion_trigger():
    from fakes import FakeTeleop
    from record_batch import MotionTrigger

    teleop = FakeTeleop()
    teleop.connect()
    trig = MotionTrigger(teleop, threshold=2.0)
    events = {"exit_early": False}
    teleop.get_action()  # not armed: nothing happens
    assert not events["exit_early"]
    trig.arm(events)
    teleop.get_action()  # first armed call sets the reference
    teleop.get_action()  # random values -> moved far more than 2 degrees
    assert events["exit_early"]


def _record(tmp: Path, sched: Path, keys: str, max_eps: int) -> str:
    cmd = [
        sys.executable, str(VPSORT / "tools" / "record_batch.py"), "--batch", "1", "--fake-hardware",
        "--no-sounds", "--no-display", "--dataset", "vp_fake", "--datasets-dir", str(tmp),
        "--sidecar", str(tmp / "side.csv"), "--refs-dir", str(tmp / "refs"), "--schedule", str(sched),
        "--episode-time-s", "1", "--max-episodes", str(max_eps), "--script-keys", keys,
    ]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ),
                         cwd=hw.REPO, timeout=600)  # fmt: skip
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


def test_record_redo_resume_and_check(tmp_path):
    sched = tmp_path / "batch1.csv"
    write_csv(build(ITEMS, 6, 1, seed=2027)[0], sched)

    # Session 1: scene start (photo + placed), ep0 save, ep1 redo then save -> 2 episodes.
    _record(tmp_path, sched, "enter,enter,enter,s,enter,r,enter,s", max_eps=2)
    # Session 2: resumes mid-scene at row 2 and records rows 2..3.
    out = _record(tmp_path, sched, "enter,enter,s,enter,s", max_eps=2)
    assert "RESUMING MID-SCENE" in out

    with open(tmp_path / "side.csv", newline="") as f:
        side = list(csv.DictReader(f))
    rows = read_schedule(sched)
    assert [int(s["episode_index"]) for s in side] == [0, 1, 2, 3]
    assert all(s["target_item"] == rows[i]["target_item"] and s["bin"] == rows[i]["bin"] for i, s in enumerate(side))
    assert (tmp_path / "refs" / "b1-s00.png").exists()

    from check_batch import check

    problems, warnings = check(rows, tmp_path / "vp_fake", tmp_path / "side.csv")
    assert problems == [], problems  # warnings are expected: 1-second test episodes hit the time limit
    import json

    info = json.loads((tmp_path / "vp_fake" / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 4
    for cam in hw.CAMERA_PATHS:
        assert info["features"][f"observation.images.{cam}"]["info"]["video.codec"] == "h264"
