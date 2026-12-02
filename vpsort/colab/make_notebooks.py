"""Write one Colab notebook per training run from a single template (vpsort/colab/train_<run>.ipynb).

  python vpsort/colab/make_notebooks.py

The cells are identical; only RUN and the suggested GPU differ. Re-run after changing the template.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vptrain import RUNS  # noqa: E402

TITLE = {
    "smolvla_vp": "SmolVLA-VP",
    "act_white_vp": "ACT-White-VP",
    "act_black_vp": "ACT-Black-VP",
    "act_mono": "ACT-Mono (end-to-end, no marker)",
    "diffusion_white_vp": "Diffusion-White-VP",
    "diffusion_black_vp": "Diffusion-Black-VP",
    "multi_task_dit_vp": "Multi-Task DiT-VP (CLIP)",
}

INTRO = """# vpsort training: {title}

Run **`{run}`** on dataset `{dataset}` (split `{split}`). Suggested runtime: **{gpu}** (Runtime → Change runtime type; High-RAM on).

One notebook = one run = one Colab session, so you can start the other notebooks in parallel sessions.
Everything this notebook writes on Drive is under `MyDrive/vpsort/ckpt/{run}/` and `MyDrive/vpsort/metrics/{run}*`.

**Before the first run** upload to `MyDrive/vpsort/`: `vp_marked_360.zip`, `vp_e2e_360.zip`, `vpsort_colab.zip`
(from `datasets/upload/` on the laptop). Nothing goes to the Hugging Face Hub.

**Cells:** 1 settings → 2 Drive + hardware → 3 install (lerobot `0793738`, SmolVLA fp32 patch) → 4 data → 5 batch probe →
6 plan → 7 launch (background) → 8 Trackio dashboard → 9 live plot → 10 queued extra runs → 11 status + checkpoints.

**Training runs detached** from the notebook: restarting the session, interrupting a cell or closing the tab does not stop
training, the metrics or the Drive sync (only a runtime disconnect/delete does). After a restart run cells 1–2, then
`sess = vt.attach(RUN)` (cell 9 does it for you). Re-running cell 7 while training runs only re-attaches.

**Resume:** if the runtime is gone, open this notebook again and run all cells: cell 7 finds the newest full checkpoint on
Drive and continues from it (the probe result is cached on Drive too).

**Checkpoints:** 4 per run (+ the final one), copied to `MyDrive/vpsort/ckpt/{run}/<step>/` within ~1 min of being saved.
Sync problems are logged in `MyDrive/vpsort/metrics/{run}.watch.log`; `vt.sync_now(RUN)` copies by hand from any cell.
"""

SETTINGS = """# 1 ─ settings
RUN = "{run}"                # this notebook's run (see vptrain.RUNS)
EXTRA_RUNS = []              # optional: runs to queue AFTER this one in the same session, e.g. ["act_mono"]
EPOCHS = None                # None = the run's default ({epochs} epochs)
TIME_BUDGET_H = 6.0          # hard cap per run (steps are cut to fit, using the measured speed)
CU_PER_HOUR = None           # compute units per hour from Colab's Resources panel, for the cost estimate
MAX_BATCH_OVERRIDE = None    # None = largest batch that fits VRAM, limited to {cap}; an int lifts the limit
AUG_BACKEND = "gpu"          # image augmentation on the GPU; "dataloader" if the GPU backend errors
"""

DRIVE_CELL = """# 2 ─ Drive, helper code, hardware
from google.colab import drive
drive.mount("/content/drive")
import importlib, pathlib, sys, zipfile
DRIVE = pathlib.Path("/content/drive/MyDrive/vpsort")
zipfile.ZipFile(DRIVE / "vpsort_colab.zip").extractall("/content/vpsort_colab")
sys.path.insert(0, "/content/vpsort_colab/colab")
import vptrain as vt
importlib.reload(vt)
hw = vt.hardware()
vt.print_hardware(hw)
spec = vt.RUNS[RUN]
print(f"run {spec.name}: dataset {spec.dataset} / split {spec.split}, suggested GPU {spec.gpu_hint}")
"""

INSTALL = """# 3 ─ install lerobot at the pinned commit + SmolVLA fp32 patch (idempotent, ~3-5 min)
vt.install()
if any(vt.RUNS[r].scheduler == "smolvla" for r in [RUN, *EXTRA_RUNS]):
    vt.check_smolvla_dtype()   # must say "trainable params are not bf16"
"""

DATA = """# 4 ─ dataset: Drive zip -> local disk (or /dev/shm when RAM allows)
data_root = vt.stage_data(spec, hw)
episodes, frames = vt.read_splits(data_root, spec)
print(f"{spec.split}: {len(episodes) if episodes else 'all'} episodes, {frames} frames")
"""

PROBE = """# 5 ─ batch probe: two short runs -> VRAM fit -> 30-step verification at the chosen batch (cached on Drive)
probe = vt.probe(spec, hw, data_root, max_batch_override=MAX_BATCH_OVERRIDE, aug_backend=AUG_BACKEND)
"""

PLAN = """# 6 ─ plan: batch, lr, steps, workers, prefetch, hours, compute units
plan = vt.plan(spec, hw, data_root, probe, epochs=EPOCHS, time_budget_h=TIME_BUDGET_H, cu_per_hour=CU_PER_HOUR)
"""

LAUNCH = """# 7 ─ launch in the background (resumes automatically from the newest full checkpoint on Drive)
if input(f"start {RUN}? [y/N] ").strip().lower() == "y":
    sess = vt.launch(spec, plan, data_root, hw, aug_backend=AUG_BACKEND)
else:
    print("not started")
"""

DASH = """# 8 ─ Trackio dashboard (local database in /content/trackio, copied to Drive every 5 min; no public link)
# If this cell errors right after the install: Runtime > Restart session (training keeps running), run cells 1-2, then this one.
vt.dashboard()
"""

LIVE = """# 9 ─ live plot from the Drive CSVs (loss, grad norm, lr, speed, data vs update time, VRAM, GPU/CPU/RAM)
# Blocks this cell until training ends; interrupt it any time (training keeps running in the background).
sess = globals().get("sess") or vt.attach(RUN)
vt.live_plot([RUN], refresh_s=30, session=sess)
"""

EXTRA = """# 10 ─ queued extra runs (one after another, after RUN has finished)
sess = globals().get("sess") or vt.attach(RUN)
sess.wait()
for r in EXTRA_RUNS:
    s = vt.RUNS[r]
    root = vt.stage_data(s, hw)
    pr = vt.probe(s, hw, root, max_batch_override=MAX_BATCH_OVERRIDE, aug_backend=AUG_BACKEND)
    pl = vt.plan(s, hw, root, pr, epochs=EPOCHS, time_budget_h=TIME_BUDGET_H, cu_per_hour=CU_PER_HOUR)
    se = vt.launch(s, pl, root, hw, aug_backend=AUG_BACKEND)
    vt.live_plot([r], refresh_s=60, session=se)
    se.wait()
"""

CKPTS = """# 11 ─ status + what is on Drive (vt.sync_now copies any finished checkpoint that is not on Drive yet)
import subprocess
for r in [RUN, *EXTRA_RUNS]:
    h = vt.attach(r)
    if h:
        h.status()
    vt.sync_now(r)
    print(subprocess.run(f"ls -la {DRIVE}/ckpt/{r} 2>/dev/null; du -sh {DRIVE}/ckpt/{r} 2>/dev/null",
                         shell=True, capture_output=True, text=True).stdout)
print(subprocess.run(f"ls -la {DRIVE}/metrics", shell=True, capture_output=True, text=True).stdout)
# For the robot: copy MyDrive/vpsort/ckpt/<run>/<step>/pretrained_model to the laptop.
"""


def cell(kind: str, text: str) -> dict:
    src = text.strip("\n").splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": src}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def notebook(run: str) -> dict:
    s = RUNS[run]
    fmt = {"run": run, "title": TITLE[run], "dataset": s.dataset, "split": s.split, "gpu": s.gpu_hint,
           "epochs": s.epochs, "cap": s.batch_cap}  # fmt: skip
    cells = [cell("markdown", INTRO.format(**fmt)), cell("code", SETTINGS.format(**fmt))]
    cells += [cell("code", c) for c in (DRIVE_CELL, INSTALL, DATA, PROBE, PLAN, LAUNCH, DASH, LIVE, EXTRA, CKPTS)]
    accel = "L4" if s.gpu_hint == "L4" else "G4"
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "machine_shape": "hm", "gpuType": accel},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main() -> None:
    for run in RUNS:
        path = HERE / f"train_{run}.ipynb"
        path.write_text(json.dumps(notebook(run), indent=1) + "\n")
        print(path)


if __name__ == "__main__":
    main()
