# vpsort: visual-prompt waste sorting on a low-cost SO-101 arm

> **This repository is a fork of [🤗 LeRobot](https://github.com/huggingface/lerobot)** (Hugging Face's
> PyTorch library for real-world robotics), cloned at upstream commit
> [`0793738`](https://github.com/huggingface/lerobot/commit/0793738ce).
> The LeRobot library code under `src/lerobot/` is unchanged. My own work is the [`vpsort/`](vpsort/) folder,
> built on top of LeRobot's robot, dataset, training and rollout APIs.
>
> For LeRobot itself (installation, supported robots, policies, documentation), see the original project:
> **https://github.com/huggingface/lerobot** · docs: https://huggingface.co/docs/lerobot

<table align="center">
  <tr>
    <td align="center" valign="top">
      <img src="vpsort/videos/rollout_preview.gif" width="240"
           alt="SO-101 arm picking an item from the mat and placing it in a bin">
    </td>
    <td align="center" valign="top">
      <img src="vpsort/logs/vp_b2_marked_samples/ep030_first.png" width="400"
           alt="Scene camera frame with a magenta ring marking the item the robot should pick">
    </td>
  </tr>
  <tr>
    <td align="center"><em>The SO-101 picks an item and places it in a bin (2× speed).</em></td>
    <td align="center"><em>Scene camera at the start of an episode. The magenta ring is the visual prompt:
      it tells the policy which item to pick.</em></td>
  </tr>
</table>

## What this project does

An SO-101 arm sorts household waste from an intake mat into two bins (white and black). Instead of a language
instruction, the robot is told **which item to pick by a marker drawn on the camera image** (a visual prompt).
At run time the operator clicks an item. The marker is drawn on every scene-camera frame and moves with the item
until the gripper closes. A policy trained on marked demonstrations then picks that item and places it in its bin.

The repository covers the whole pipeline on real hardware, from data collection to on-robot evaluation:

| Stage | What I built | Main files |
|---|---|---|
| Hardware setup | One config for ports, cameras, calibration ids and codec; camera checks that lock and verify white balance/exposure (USB autosuspend silently resets them) | [`hw.py`](vpsort/hw.py), [`tools/camera_check.py`](vpsort/tools/camera_check.py), [`CAMERA_NOTES.md`](vpsort/CAMERA_NOTES.md) |
| Experiment design | Balanced recording schedule: 12 seen items, every item picked equally often into each bin and from each mat position, controlled item co-occurrence | [`tools/make_schedule.py`](vpsort/tools/make_schedule.py), [`schedule/`](vpsort/schedule/) |
| Data collection | Teleoperated batch recorder (episode index = schedule row, resumable mid-scene, motion-triggered start) and a checker for frame rate, dropped frames and schedule alignment | [`tools/record_batch.py`](vpsort/tools/record_batch.py), [`tools/check_batch.py`](vpsort/tools/check_batch.py) |
| Labelling | Automatic target detection from the first/last frame vs. an empty-mat photo, a click-to-correct labelling window and review contact sheets | [`segment.py`](vpsort/segment.py), [`tools/label_targets.py`](vpsort/tools/label_targets.py), [`tools/review_labels.py`](vpsort/tools/review_labels.py) |
| Dataset building | Marked datasets (marker drawn on every scene frame, with position jitter) and unmarked end-to-end baselines, merged into train splits | [`tools/markers.py`](vpsort/tools/markers.py), [`tools/make_marked_dataset.py`](vpsort/tools/make_marked_dataset.py), [`tools/build_splits.py`](vpsort/tools/build_splits.py) |
| Training | One Colab notebook per run (ACT, Diffusion, Multi-Task DiT, SmolVLA): batch size fitted to GPU memory, learning-rate scaling, crash-safe checkpoint sync and resume from Google Drive | [`colab/vptrain.py`](vpsort/colab/vptrain.py), [`colab/make_notebooks.py`](vpsort/colab/make_notebooks.py) |
| Mixed-precision fix | Patch that keeps SmolVLA's trainable action expert in fp32 under bf16 autocast | [`patches/smolvla_fp32_expert.patch`](vpsort/patches/smolvla_fp32_expert.patch), [`tools/check_smolvla_dtype.py`](vpsort/tools/check_smolvla_dtype.py) |
| On-robot evaluation | Click-to-prompt rollout around `lerobot-rollout`: marker tracking until grasp, early stop when there's no progress, a check that the item is gone, retries, and a per-attempt log | [`tools/test_policy.py`](vpsort/tools/test_policy.py), [`marker_track.py`](vpsort/marker_track.py) |

## Data

- **360 teleoperated episodes** in 3 batches (about 128k frames at 30 fps, 640×480), with two cameras: a fixed
  scene camera and a wrist camera. Videos are H.264.
- 12 seen items, 6 per bin (sorting rule in [`rules/primary.txt`](vpsort/rules/primary.txt)).
- Datasets and checkpoints stay local and are not part of this repository. Episode logs, labels, splits and
  sample frames are in [`vpsort/logs/`](vpsort/logs/) and [`vpsort/labels/`](vpsort/labels/).

## Policies compared

| Run | Data | Policy |
|---|---|---|
| `smolvla_vp` | marked, both bins | SmolVLA (fp32 action expert) |
| `act_white_vp` / `act_black_vp` | marked, one bin each | ACT |
| `act_mono` | unmarked baseline | ACT |
| `diffusion_white_vp` / `diffusion_black_vp` | marked, one bin each | Diffusion Policy |
| `multi_task_dit_vp` | marked, both bins | Multi-Task DiT |

On-robot evaluation is in progress. Observed failure modes and their analysis are documented in
[`vpsort/PROGRESS.md`](vpsort/PROGRESS.md).

## Repository layout

```
vpsort/
├── hw.py, segment.py, marker_track.py, fakes.py   core modules
├── tools/        recording, labelling, dataset building, camera checks, policy rollout
├── colab/        training helper + one notebook per run
├── patches/      SmolVLA fp32-expert patch (applied on Colab only)
├── config/       mat region, marker style, scene camera settings
├── schedule/     generated recording schedules + balance reports
├── labels/       target labels per batch
├── logs/         episode sidecars, splits, attempt logs, sample frames
├── tests/        pytest suite (runs without the robot: fake hardware)
├── videos/       demo GIF
└── *.md          operator guides and progress log
```

## Getting started

Set up LeRobot as described in the [upstream README](https://github.com/huggingface/lerobot#readme). Then, from
the repository root:

```bash
uv run --no-sync python -m pytest vpsort/tests -c vpsort/pytest.ini     # tests, no hardware needed
uv run --no-sync python vpsort/tools/camera_check.py --fixed            # check cameras
uv run --no-sync python vpsort/tools/record_batch.py --batch 1          # record a batch
uv run --no-sync python vpsort/tools/check_batch.py --batch 1           # check it
```

Step-by-step operator guides:
- [Pre-recording checklist](vpsort/PRE_RECORDING_CHECKLIST.md)
- [Recording guide](vpsort/RECORDING_GUIDE.md)
- [Rollout guide](vpsort/ROLLOUT_GUIDE.md) (testing a trained policy on the robot)
- [Camera notes](vpsort/CAMERA_NOTES.md)

Ports, camera paths and calibration ids in [`vpsort/hw.py`](vpsort/hw.py) are specific to my setup; change them
for yours.

## Credits and license

Built on [LeRobot](https://github.com/huggingface/lerobot) by Hugging Face, licensed under Apache 2.0 (see
[`LICENSE`](LICENSE)). The policies (ACT, Diffusion Policy, Multi-Task DiT, SmolVLA) and the SO-101 drivers come
from LeRobot. If you use LeRobot, please cite the original project:

```bibtex
@misc{cadene2024lerobot,
    author = {Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascal, Caroline and Choghari, Jade and Meftah, Khalil and Ellerbach, Maxime and Moss, Jess and Wolf, Thomas},
    title = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
    howpublished = "\url{https://github.com/huggingface/lerobot}",
    year = {2024}
}
```
