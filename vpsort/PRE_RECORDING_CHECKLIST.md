# Pre-recording checklist

Go through this list **every time** before you start or continue a batch. It takes about 5 minutes.
All commands run from the lerobot folder:

```bash
cd "/home/ga1nang/Career/interesting works/so-101-setup/lerobot"
```

Full operator guide: `RECORDING_GUIDE.md`. Camera background: `CAMERA_NOTES.md`.

---

## A. Hardware (arm and USB)

- [ ] Follower 12 V plug pushed in; motor cables seated.
- [ ] Both arms and both cameras are plugged in. Check that all four show up:
  ```bash
  ls /dev/serial/by-id/ /dev/v4l/by-id/
  ```
  You need: `…5B90101744-if00` (follower), `…5B79083370-if00` (leader), `…Brio_100…-video-index0`
  (scene), `…Generic_USB_HD_Camera…-video-index0` (wrist).
- [ ] Calibration files are present. **Never recalibrate.**
  ```bash
  ls ~/.cache/huggingface/lerobot/calibration/robots/so_follower/ ~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/
  ```
  You need `so101_follower_std.json` and `so101_leader_std.json`. If the folder names differ, look for the
  two files with `find ~/.cache/huggingface/lerobot/calibration -name "*_std.json"`.
- [ ] Free disk space is more than about 5 GB: `df -h .`

## B. Workspace

- [ ] Light-brown intake mat in its usual place; the fold lines mark the placement area.
- [ ] **White bin = NEAR box (front-left), black bin = FAR box (back-left).** Not moved, not swapped.
- [ ] Both bins are **empty**.
- [ ] Nothing on the mat. The 12 items are off the table and out of the camera's view.
- [ ] Lighting: same lamps on, same positions, same curtains as the earlier sessions of this batch.
- [ ] Nothing new in view of the scene camera (cups, phone, cables).

## C. Teleoperate check (arm moves correctly)

Do this **before** the camera step: teleoperation reopens the cameras, and step D applies the recording
settings again afterwards.

- [ ] Leader arm at the home pose, then start teleoperation:
  ```bash
  uv run --no-sync lerobot-teleoperate \
      --robot.type=so101_follower --robot.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90101744-if00 --robot.id=so101_follower_std \
      --robot.cameras="{ scene: {type: opencv, index_or_path: /dev/v4l/by-id/usb-046d_Brio_100_2629APTR3DJ8-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: /dev/v4l/by-id/usb-Generic_USB_HD_Camera_200910120001-video-index0, width: 640, height: 480, fps: 30, fourcc: MJPG}}" \
      --teleop.type=so101_leader --teleop.port=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79083370-if00 --teleop.id=so101_leader_std \
      --display_data=true
  ```
- [ ] No calibration prompt and no `motors do not match` error. If you see either: **Ctrl+C, don't calibrate**, ask first.
- [ ] The follower doesn't jerk at start-up and follows the leader smoothly, with no lag or shaking.
- [ ] Gripper opens and closes fully.
- [ ] The arm reaches all **four mat corners** and the inside of **both bins** without hitting the bin edges.
- [ ] No overheating or torque errors in the terminal during 1–2 minutes of moving.
- [ ] The rerun window shows both cameras live; the wrist view follows the gripper.
- [ ] Bring the leader back to **home**, then stop with **Ctrl+C**. Teleoperation must be stopped before
      recording (both use the same USB ports).

## D. Cameras (needed after every reboot or replug)

- [ ] Apply the batch's fixed camera settings and check the light:
  ```bash
  uv run --no-sync python vpsort/tools/camera_check.py --fixed
  ```
  Check every line:
  - [ ] scene: `auto_exposure 1`, `exposure_time_absolute 300`, `gain 115`, `white_balance_temperature 4700`,
        `exposure_dynamic_framerate 0`
  - [ ] wrist: `auto_exposure 3` (auto), `exposure_dynamic_framerate 0`, `power_line_frequency 1`
  - [ ] both: **MJPG 640x480**, measured **about 30 distinct frames/s** (29–31)
  - [ ] the last scene line ends with **`OK`**. If it says **`DIFFERENT LIGHTING`**, fix the lights and run
        it again. Don't record until it says OK.
- [ ] Open the snapshots and look at them:
  `vpsort/logs/camera_check/scene.png` shows the whole mat and both bins, is sharp and not too bright or dark.
  `vpsort/logs/camera_check/wrist.png` shows the gripper view and isn't black.
- [ ] Don't use `--lock` in the middle of a batch. It picks new values, so the sessions no longer match.

## E. Where the batch stands

- [ ] Check the batch before you start:
  ```bash
  uv run --no-sync python vpsort/tools/check_batch.py --batch 1
  ```
  - [ ] No **problems**: dataset episodes = sidecar rows.
  - [ ] Note the **next row** / scene. The recorder continues there by itself.
  - [ ] If it says `dataset has N episodes but … sidecar has M rows`: **stop, don't record**, ask first.

## F. Start the recorder

- [ ] **Leader arm at the home pose** before you start (the follower jumps to the leader when it connects).
- [ ] Start:
  ```bash
  uv run --no-sync python vpsort/tools/record_batch.py --batch 1
  ```
  (`--batch 2` for batch 2.)
- [ ] Watch the start-up lines:
  - [ ] **No** `The scene camera is on AUTO exposure` warning. If you see it: `q`, go back to D.
  - [ ] **No** `motors do not match the calibration file`. If you see it: **stop, don't calibrate**, ask first.
  - [ ] `Failed to enable torque … retrying` is fine once. If it fails again: check the 12 V plug and cables, then restart.
  - [ ] The scene number shown matches the next row from E.
- [ ] The rerun window shows both cameras live.

## G. First episode of the session (sanity check)

- [ ] When the scene starts, the mat is empty before you press Enter (that's the empty-mat photo).
- [ ] After the first episode, the summary shows **fps about 29.9** and low repeat percentages
      (scene and wrist below about 5 %).
- [ ] The follower went to the **commanded** bin, and the commanded bin matches the near/far layout.
- [ ] `s` prints `SAVED episode i (n/120 done)`.

If any of these look wrong, press `r` (redo), then `q` at the next prompt, and check before you go on.

## H. While recording (reminders)

- 6 items per scene, nearly touching is fine, **never stacked**, all visible, varied angles.
- Move the leader right after pressing Enter. Top-down grasp, then commanded bin, then **back home**, then →.
- Two items lifted, wrong item, wrong bin, item dropped outside, or time limit: **redo**.
  A nudged neighbour or a corrected grasp: **save**.
- After `s`, keep the leader still for a few seconds while it saves.
- Stop only at a prompt with `q`, never Ctrl+C while recording.
- Take a break every ~30 episodes (5 scenes).
- If the room light changes a lot (sun, a lamp switched), stop with `q` and rerun D.

## I. After the session

- [ ] ```bash
  uv run --no-sync python vpsort/tools/check_batch.py --batch 1
  ```
  Send the output for review.
- [ ] Note anything unusual (light change, a glitch, a redo you weren't sure about) with the episode number.

## J. After finishing a whole batch (120/120)

Replace `1` with the batch number (`vp_b1`, `batch1.csv`, …) everywhere below.

### J1. Automatic checks

- [ ] The checker shows **120/120 schedule rows recorded** and ends with **OK**:
  ```bash
  uv run --no-sync python vpsort/tools/check_batch.py --batch 1
  ```
- [ ] Per-episode summary from the log (status, timeouts, fps, duration, repeated frames, long episodes):
  ```bash
  uv run --no-sync python - <<'PY'
  import pandas as pd
  s = pd.read_csv("vpsort/logs/vp_b1_episodes.csv"); sch = pd.read_csv("vpsort/schedule/batch1.csv")
  print(len(s), "rows", s.status.value_counts().to_dict(), "timeouts", int(s.timeout.sum()))
  print("log = schedule:", bool(((s.target_item.values == sch.target_item.values) & (s.bin.values == sch.bin.values)).all()))
  for c in ["fps_effective", "duration_s", "dup_scene_pct", "dup_wrist_pct", "start_wait_s"]:
      print(f"{c:15s}", s[c].describe()[["min", "50%", "max"]].round(2).to_dict())
  print("fps < 29.5:", s.episode_index[s.fps_effective < 29.5].tolist())
  print("repeats > 5 %:", s.episode_index[(s.dup_scene_pct > 5) | (s.dup_wrist_pct > 5)].tolist())
  print("longer than 25 s:", s.episode_index[s.duration_s > 25].tolist())
  PY
  ```
  You want: all rows `ok`, 0 timeouts, `log = schedule: True`, fps about 29.9. Write down the episode
  numbers in the last three lists; you watch them in J3.
- [ ] Lighting per scene (mat colour in each empty-mat photo):
  ```bash
  uv run --no-sync python - <<'PY'
  import cv2, glob
  for r in sorted(glob.glob("vpsort/labels/refs/vp_b1/*.png")):
      print(r.split("/")[-1], "B/G/R", cv2.imread(r)[120:300, 220:400].reshape(-1, 3).mean(0).round(0))
  PY
  ```
  There should be **20 photos**. Note which scenes were at night and which in daylight (B and R shift by about
  20–30 when the light changes); this goes into the paper and the analysis.

### J2. The data opens and decodes

- [ ] Every episode's first and last frame decodes (takes about 1 minute):
  ```bash
  uv run --no-sync python - <<'PY'
  from lerobot.datasets import LeRobotDataset
  ds = LeRobotDataset("local/vp_b1", root="datasets/vp_b1"); ep = ds.meta.episodes; bad = []
  for i in range(ds.num_episodes):
      for j in (int(ep["dataset_from_index"][i]), int(ep["dataset_to_index"][i]) - 1):
          try: assert ds[j]["observation.images.scene"].shape == (3, 480, 640)
          except Exception as e: bad.append((i, repr(e)[:60]))
  print(ds.num_episodes, "episodes", ds.num_frames, "frames; decode problems:", bad or "none")
  PY
  ```

### J3. Watch episodes (only you can judge these)

The computer can't tell whether the right item went into the commanded bin. Play episodes back:
```bash
uv run --no-sync lerobot-dataset-viz --repo-id local/vp_b1 --root datasets/vp_b1 --episode-index 0
```
- [ ] The episodes you wrote down in J1: all long ones and low-fps ones, and the 3–4 with the most repeats
      (the repeats list can be long; ~5–17 % scene repeats are acceptable).
- [ ] At least 5 random others, spread over the batch (beginning, middle, end).
- For each, check: the **scheduled item** (see `vpsort/schedule/batch1.csv`, row = episode number) is picked,
  only that item is lifted, it lands in the **scheduled bin**, the arm returns home, and both camera views
  are sharp and smooth.
- [ ] Write down any bad episode number. **Don't delete anything yourself**; it gets replaced in a copy.

### J4. Back up and tidy up

- [ ] Back up the dataset (it's the only copy) together with its log and empty-mat photos:
  ```bash
  B=~/vp_backup_$(date +%F); mkdir -p $B
  cp -r datasets/vp_b1 vpsort/logs/vp_b1_episodes.csv vpsort/labels/refs/vp_b1 $B/
  du -sh datasets/vp_b1 $B
  ```
  Better still, also copy `$B` to an external drive.
- [ ] Take the items out of the bins and off the mat; switch off the follower's 12 V supply.
- [ ] Note for the paper: dates and times, light (night or day per scene), anything unusual, and any
  bad episodes from J3.
- [ ] Send the outputs of J1–J2 and your J3 notes for review.
