# Recording guide — visual-prompt waste sorting

All commands run from the lerobot folder:
`cd "/home/ga1nang/Career/interesting works/so-101-setup/lerobot"`
Data stays local in `datasets/` (nothing is uploaded).

## 1. Before every session (5 min)

1. **Workspace:** intake mat in front of the robot. Bins: **white bin = the NEAR box (front-left), black bin =
   the FAR box (back-left)**, both fixed in place; never move or swap them. Lights on, curtains closed; keep the lighting the same for the whole batch.
2. **Same lighting as the first session** (same lamps on, same positions, curtains the same), then apply
   the batch's fixed camera settings (needed after every reboot or camera replug; see `CAMERA_NOTES.md`):
   `uv run --no-sync python vpsort/tools/camera_check.py --fixed`
   It must end with **"… OK"** (mat colour within 8 % per colour channel of the batch's empty-mat photos). If it says
   **DIFFERENT LIGHTING**, fix the lights and run it again; don't record.
   (`--lock` settles fresh values; only use it before a new setup's first session, and then update
   `vpsort/config/scene_camera.json`.)
3. **Leader arm at the home pose.** The follower jumps to the leader's position when it connects.
4. Only for the first session: teleoperate once to all four mat corners and into both bins, to check
   that the arm reaches everywhere.

## 2. Start (or continue) a batch

```bash
uv run --no-sync python vpsort/tools/record_batch.py --batch 1
```
- The same command continues where you stopped, even mid-scene, so episode number = schedule row.
- Batch 2 on Monday: `--batch 2`.
- First time only: a dry run with `--batch 1 --dataset vp_test --max-episodes 6` (one scene), then send me the output.

A rerun window shows both cameras. The voice reads each instruction aloud.

## 3. At the start of each scene (20 scenes per batch)

1. Screen: **SCENE n/20**. Take everything **out of both bins**, clear the mat, arm at home.
2. Press **Enter**. This takes the empty-mat photo, so nothing may be on the mat.
3. Screen: **PLACE THESE 6 ITEMS**. Put exactly those 6 items on the mat, **in random positions and at
   varied angles** (0°, 45°, 90°, 135°). Flip flat items now and then.
   - Tight clutter is fine; items may almost touch.
   - **Never stack or overlap** items, and every item must be visible from the scene camera.
   - Keep the other 6 items off the table and out of view.
4. Press **Enter**.

## 4. Each episode (6 per scene)

1. Screen and voice: **PICK: <ITEM> → <WHITE/BLACK> BIN**. Find that item on the mat.
2. With the arm at home, press **Enter** ("armed"), then put your hands on the leader.
3. **Move immediately.** Recording starts the moment the leader moves.
4. Top-down approach → grasp only the target → move to the **commanded** bin (even if it's the "wrong"
   bin for that item; that's on purpose) → release → **return home** and stop.
5. Press **→ (Right arrow)** to end the episode. The limit is 30 s.
6. The screen shows duration and fps. Press **s** to save, or **r** to redo the same pick.

Leave picked items in the bins until the scene is finished.

## 5. Keys

| When | Key | Effect |
|---|---|---|
| Scene / episode prompts | Enter (or space) | continue / arm |
| Scene / episode prompts | q | quit cleanly (everything saved stays) |
| While recording | → | end the episode |
| While recording | ← | throw it away and redo the same pick |
| While recording | Esc | end the episode, then quit after you press s/r |
| After the episode | s / r | save / redo |

## 6. When to keep and when to redo

| Situation | What to do |
|---|---|
| A neighbour was nudged | **save**: the next episode starts from the new layout |
| A slow or corrected grasp, but the pick finished | **save** (recoveries are useful data) |
| **Two items lifted** at once | **redo** (← or r) |
| Wrong item picked, or the item went into the wrong bin | **redo** |
| Item dropped outside the bin, or "TIME LIMIT REACHED" without finishing | **redo** |

For a redo, the screen says "put <ITEM> back on the mat": put it anywhere free on the mat and leave the
others where they are. If something fell off the mat, put it back too.

## 7. Breaks and stopping

- Stop at any **prompt** with **q**. The next run continues at the right row.
- Avoid Ctrl+C while recording: that episode would be lost (earlier ones are safe).
- Take a short break every ~30 episodes (5 scenes). Tired demonstrations hurt the policy.
- One batch is about 2–2.5 h: 120 episodes of ~15–20 s each, plus resets and 20 scene setups.

## 8. After each session

```bash
uv run --no-sync python vpsort/tools/check_batch.py --batch 1
```
It shows rows done, the next row, fps and warnings:
- **"repeated … frames"**: a camera dropped frames. Check the lighting and the USB connections.
- **"time limit"**: check whether that pick really finished.

Send me the output.

## 9. If something goes wrong

| Message | Fix |
|---|---|
| `follower arm: Failed to enable torque … retrying` | It retries once by itself. If it still fails: push in the 12 V plug and the motor cables, then rerun the same command |
| `motors do not match the calibration file. NOT recalibrating` | **Do not calibrate.** Stop and tell me |
| `The scene camera is on AUTO exposure` | Press q, run `camera_check.py --lock`, start again |
| Recording starts before you move | The leader is jittering. Tell me; we raise `--start-threshold` |
| Follower jerks at start-up | The leader wasn't at home when the program started. Keep the leader at home before starting |
| `dataset has N episodes but … sidecar has M rows` | Stop and tell me; don't record further |
