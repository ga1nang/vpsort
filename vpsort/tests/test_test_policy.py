"""test_policy.py helpers: bin selector, task per pick, log columns (no robot).

Run:  ../.venv/bin/python -m pytest vpsort/tests -c vpsort/pytest.ini"""

from __future__ import annotations

import csv
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

VPSORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VPSORT))
sys.path.insert(0, str(VPSORT / "tools"))

import test_policy as tp  # noqa: E402


def test_tasks_match_training_and_bin_lookup():
    assert tp.task_bin("Pick the marked item and place it in the black bin") == "black"
    assert tp.task_bin(tp.TASKS["white"]) == "white"
    assert tp.task_bin("something else") is None


def test_rollout_argv_uses_the_chosen_task(tmp_path):
    (tmp_path / "config.json").write_text('{"type": "smolvla", "input_features": {"observation.images.camera1": {}}}')
    args = types.SimpleNamespace(policy=tmp_path, duration=25, task=tp.TASKS["white"], n_action_steps=30, display=False)
    argv = tp.rollout_argv(args, tp.TASKS["black"])
    assert f"--task={tp.TASKS['black']}" in argv
    assert any(a.startswith("--rename_map=") for a in argv)
    assert f"--task={tp.TASKS['white']}" in tp.rollout_argv(args)


def test_log_adds_new_columns_without_misaligning(tmp_path, monkeypatch):
    log = tmp_path / "log.csv"
    monkeypatch.setattr(tp, "LOG", log)
    tp.log_attempt({"time": "t0", "item": "a", "outcome": "s"})  # old format, no "task"
    tp.log_attempt({"time": "t1", "item": "b", "outcome": "f", "task": tp.TASKS["black"]})
    tp.log_attempt({"time": "t2", "item": "c", "outcome": "s", "task": tp.TASKS["white"]})
    rows = list(csv.DictReader(open(log)))
    assert [r["item"] for r in rows] == ["a", "b", "c"]
    assert [r["task"] for r in rows] == ["", tp.TASKS["black"], tp.TASKS["white"]]


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display for Tk")
def test_window_bin_selector(monkeypatch):
    import tkinter as tk

    frame = np.full((480, 640, 3), 120, np.uint8)
    keys = []

    def fake_mainloop(self, *a):  # drive the window: click, press a key, Enter
        self.update()
        canvas = next(w for w in self.winfo_children() if isinstance(w, tk.Canvas))
        canvas.event_generate("<Button-1>", x=200, y=150)
        for k in keys:
            self.event_generate(k)
        self.event_generate("<Return>")
        self.update()

    monkeypatch.setattr(tk.Tk, "mainloop", fake_mainloop)
    keys[:] = ["b"]
    point, _, bin_ = tp.pick_point(frame_rgb=frame, bin_choice="white")
    assert point == (200.0, 150.0) and bin_ == "black"
    keys[:] = []
    assert tp.pick_point(frame_rgb=frame, bin_choice="black")[2] == "black"  # preset kept
    assert tp.pick_point(frame_rgb=frame)[2] is None  # ACT: no selector
