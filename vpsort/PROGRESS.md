# PROGRESS — visual-prompt waste sorting (AI4SC 2027)

Updated 2026-11-28 (night). Plan: `~/.claude/plans/pasted-content-id-e03a-0-your-lexical-hamming.md`.
All data stays local in `../datasets/` (repo_id prefix `local/`, no Hugging Face upload, no HF_USER needed).
Run everything from the lerobot folder with `uv run --no-sync …` (a plain `uv run` re-syncs the venv).

## Status

| Phase | Item | State |
|---|---|---|
| 0 | Version / GPU / tool audit | done (below) |
| 0 | Cameras: MJPG 640×480 @ 30 fps, measured | done — scene 30.0, wrist 30.3 distinct frames/s |
| 0 | Camera settings (`camera_check.py --lock`, v4l-utils) | done 29 Nov: scene manual 30 ms + fixed WB; wrist auto with dynamic frame rate OFF; both 50 Hz. Fixes the wrist frame drops over the black mat — see `CAMERA_NOTES.md`. Lost on replug/reboot; the recorder warns |
| 0 | SmolVLA bf16 check | done — **bf16 present, fix needed** (below) |
| 0 | fp32-expert patch for Colab | done 30 Nov: `patches/smolvla_fp32_expert.patch` (applied only on Colab by the notebooks); runtime-emulated on CPU: 155/155 trainable tensors fp32, bf16-autocast forward/backward OK, fp32 grads |
| 3 | Training datasets `vp_marked_360` / `vp_e2e_360` (`tools/build_splits.py`) | built 30 Nov (marker jitter 8 px) — see Phase 3 below |
| 3 | Colab notebooks, one per run (`colab/train_<run>.ipynb`, helper `colab/vptrain.py`) | done 30 Nov, tested (`tests/test_vptrain.py`) + local 3-step smoke of every run |
| 1 | `make_schedule.py` + `schedule/batch{1,2}.csv` + `report.txt` | done, tested |
| 1 | `record_batch.py` | done, tested with fake hardware; **real-robot dry run pending** |
| 1 | `check_batch.py` | done, tested |
| 1 | `camera_check.py` | done, run on the real cameras |
| 1 | Dry run (1 scene, 6 episodes → `datasets/vp_test`) | run 3 (final brown mat, 29 Nov 01:0x) PASSED: 6/6 episodes, 29.9 fps, 11.9–13.7 s, wrist repeats 1.6–3.5 %, scene 0 %; episode 5 lost to a keyboard auto-repeat bug and re-recorded after a resume (stored in a second video file, `file-001.mp4`, which is normal for v3 resume); `check_batch` OK. Runs 1–2 deleted. Run 1, 29 Nov: 6/6 episodes aligned with the schedule, 29.9 fps, 12.6–20.4 s, start delay 0.3–0.8 s, all 6 picks went to the scheduled bin (far box = black, near box = white); `check_batch` OK |
| 2 | `tools/label_targets.py` (auto suggestion + review window), `segment.py`, `tools/markers.py` + `config/marker.json` | done 30 Nov, tested (`tests/test_phase2.py`, 5 tests); **labelling by the user pending** |

Labels done by the user (30 Nov): b1 39 auto / 81 click, b2 75/45, b3 47/73; no skips. Auto suggestion within 20 px of the final label: b1 84 %, b2 81 %, b3 87 % (median distance 0–3 px) — for the paper. `tools/review_labels.py --batch N` writes per-scene contact sheets (`labels/review/vp_bN/`) and flags suspicious labels; remaining flags (b1 10, b2 15, b3 18) are almost all low-contrast items (metal cap, folded carton, nail clippers) and looked correct on the sheets; b1 ep 17 (stained paper next to the gripper) worth a look. `label_targets.py --episodes 5,17` reopens chosen episodes.

Phase 2 labelling (30 Nov): `segment.detect_target` = item present in the first frame (vs the empty-mat photo), gone in the last frame, mat again there; searched in `config/mat_region.json` minus the arm (white/grey/black region grown from its base; saturation threshold = 0.7 × the mat's, because the white arm looks yellowish in daylight); pieces < 10 px apart merged (cable ring); regions touching the arm ranked last. Auto flags on b1/b2/b3: ok 99/97/102, edge 15/18/9, none 4/3/8, ambiguous 2/2/1. Spot check: 24/24 random `ok` suggestions correct; `edge` mostly correct but not all (e.g. b1 ep 17: the target is hidden under the gripper). Misses thin metal items (nail clippers, b3 ep 7/19; data fine). The window draws the real `draw_marker` ring. Frames cached in `labels/frames/vp_bN/` (≈80 MB per batch). Output `labels/bN_targets.csv`; the report gives the auto accuracy vs the reviewed points (spec: accuracy on hand-checked episodes).

Tests: `uv run --no-sync pytest vpsort/tests -c vpsort/pytest.ini` → 6 passed (schedule constraints for
scene sizes 6 and 3, determinism, repeated-frame detector, motion trigger, fake recording with redo +
mid-scene resume + check_batch + H.264 + camera keys).

## Phase 0 audit

| Item | Finding |
|---|---|
| Versions | lerobot 0.7.1 (editable, this repo), torch 2.15.0+cu132, CUDA 13.2, torchcodec 0.17.0 (CPU), PyAV 15.1, ffmpeg 6.1.1, OpenCV 4.13, transformers 5.22.2 (installed tonight with `--inexact`, nothing removed) |
| GPU | RTX 3050 Laptop, 3770 MiB usable, bf16 supported |
| lerobot-record flags (0.7.1) | `--resume`, `--dataset.push_to_hub`, `--dataset.rgb_encoder.{vcodec,crf,…}`, `--dataset.episode_time_s`, `--dataset.reset_time_s`, `--dataset.root`, `--dataset.no_stamp` exist. `--resume` needs `--dataset.root`. Not used by us: the recorder calls the Python API |
| H.264 | `RGBEncoderConfig(vcodec="h264", crf=23)` valid, libx264 present; verified in recorded test datasets |
| edit-dataset ops | `merge` (`--new_repo_id`, `--new_root`, `--operation.repo_ids/roots`; task strings are unioned), `delete_episodes` (needs `--root` **and** `--new_root`, else it writes to ~/.cache; keeps `_old`), `split`, `modify_tasks` (in place; `episode_tasks` keys are episode indices; Python: `lerobot.datasets.dataset_tools.modify_tasks`), `recompute_stats`, `reencode_videos`, `info` |
| lerobot-rollout | strategies base/sentry/highlight/dagger/episodic; inference sync/rtc/remote; no camera-frame hook → Phase 5 needs its own loop |
| SmolVLA config | `empty_cameras` (default 0), `n_action_steps` 50, `chunk_size` 50, `train_expert_only` True, `freeze_vision_encoder` True; generic `--policy.dtype`, `--policy.use_amp` |
| **SmolVLA dtype** | `lerobot/smolvla_base`: trainable = 129 bf16 tensors + 26 fp32 (99.9 M params); action expert 129 bf16 + 16 fp32. **The Singh 2026 fix is needed.** Log: `logs/phase0_smolvla_dtype.log` |
| Frame timing | Dataset timestamps are synthetic (`frame_index/fps`); dropped frames only show live → the recorder logs fps and repeated-frame % per camera in the sidecar |
| Anonymity | `meta/info.json` stores no repo_id/username |

## Files

- `hw.py` — the only place with ports, camera paths/keys, resolution, calibration IDs, codec, record task.
- `items_seen.csv`, `rules/primary.txt`, `rules/swap_de.txt`.
- `tools/make_schedule.py` → `schedule/batch1.csv`, `batch2.csv`, `report.txt` (seed 2027).
  Per batch: each item 10 picks, 5 W / 5 B; every scene 3 W / 3 B; every pick position 10 W / 10 B;
  item × position 1–2 per batch (3–4 total); pair co-occurrence 4–5 per batch (8–10 total).
- `tools/record_batch.py` — sidecar `logs/vp_bN_episodes.csv`, empty-mat refs `labels/refs/vp_bN/<scene>.png`.
- `tools/check_batch.py`, `tools/camera_check.py`, `tools/check_smolvla_dtype.py`, `fakes.py`, `tests/`.
- `tools/make_marked_dataset.py` → `vp_bN_marked` / `vp_bN_e2e`; `tools/build_splits.py` → `vp_marked_360`,
  `vp_e2e_360` (+ `meta/vpsort_splits.json`) and `datasets/upload/*.zip`.
- `colab/vptrain.py` (probe / plan / launch / metrics / resume), `colab/make_notebooks.py` → `colab/train_<run>.ipynb`.

## Phase 3 — Colab training (30 Nov plan: `~/.claude/plans/giggly-drifting-wreath.md`)

Data: all 3 batches. `make_marked_dataset.py --batch N --jitter-px 8` (marker shifted ≤ 8 px per episode, offsets in
`logs/vp_bN_marked_markers.csv`) and `--mode e2e`; `build_splits.py` merges b1, b2, b3 in that order. White/black
runs use `--dataset.episodes` from `meta/vpsort_splits.json` (stats of the full marked set). Drive only, no Hub.
Built 30 Nov (6 writers in parallel, ~35 min): **vp_marked_360** 360 episodes / 128 638 frames / 2.2 GB (white 180 / 66 409,
black 180 / 62 229); **vp_e2e_360** 180 / 64 366 / 1.1 GB. H.264, `scene`/`wrist`, stats present. Zips in
`datasets/upload/` (3.2 GB). Per-batch intermediates `vp_bN_marked` / `vp_bN_e2e` kept.
Local checks 30 Nov: 3-step `lerobot-train` smoke of every run at batch 2 — ACT ×3 and SmolVLA OK on the 3050
(GPU augmentation, bf16, checkpoints); Diffusion and DiT OOM on 3.7 GB at batch 2 (U-Net + Adam ≈ 4 GB) but pass the
same smoke on CPU; kill-and-resume from a Drive-style checkpoint OK. `tests/` 26 passed.

Runs (`vptrain.RUNS`; base batch / lr = the policy preset the lr belongs to; lr × √(B/base), ≤ 4×):

| run | data | policy | base B / lr | cap | epochs | GPU |
|---|---|---|---|---|---|---|
| smolvla_vp | marked, all | `lerobot/smolvla_base`, scene→camera1, wrist→camera2, warmup 5 %, cosine decay = steps, fp32 expert | 64 / 1e-4 | 256 | 10 | G4 |
| act_white_vp / act_black_vp | marked, white / black | ACT, full 480×640 | 8 / 1e-5 (+ backbone) | 128 | 25 | L4 |
| act_mono | e2e, all | ACT | 8 / 1e-5 | 128 | 25 | L4 |
| diffusion_white_vp / _black_vp | marked, white / black | Diffusion, resize 240×320 | 64 / 1e-4 | 256 | 30 | L4 |
| multi_task_dit_vp | marked, all | Multi-Task DiT (CLIP), resize 240×240, random crop 224 | 320 / 2e-5 | 320 | 20 | G4 |

All runs: `--accelerator.mixed_precision=bf16`, ColorJitter-style augmentation on the GPU
(`--dataset.image_transforms.enable=true --dataset.image_transforms.backend=gpu`), seed 1000, Trackio on.
Batch = largest multiple of 8 whose measured peak (`mem_gb`, two 6-step probes + a linear fit) stays under 85 % of
VRAM, then the cap; verified by a 30-step run. Workers = CPUs − 1, prefetch from 50 % of free RAM.
Steps = epochs × frames / batch, cut by `TIME_BUDGET_H`. 4 checkpoints per run.

Colab procedure: upload `datasets/upload/{vp_marked_360,vp_e2e_360,vpsort_colab}.zip` to `MyDrive/vpsort/`, open
`colab/train_<run>.ipynb` (one session per run), run all cells; it resumes from Drive if the session dies.
Drive layout: `ckpt/<run>/<step>/pretrained_model` (every checkpoint; the newest also keeps `training_state`),
`metrics/<run>.csv|.log`, `metrics/system_<run>.csv`, `metrics/probe_<run>.json`, `metrics/run_<run>.json`, `trackio/`.
Fix 30 Nov (user: no `ckpt/` folder on Drive): the first version synced from threads inside the notebook kernel (silently dead after one exception, cleared output hid it; a kernel restart also killed them and broke training's stdout pipe). Now training and a watcher run as detached processes writing to files; Drive copies are contents-only (`copyfile` via `.part`), every sync error goes to `metrics/<run>.watch.log`; `vt.attach(RUN)` / `vt.sync_now(RUN)` from any cell. Tested locally: launcher killed right after start → training continued, 4/4 checkpoints on the fake Drive, newest resumable, 40/40 exact metric rows, Trackio copied, 0 sync errors. Steps in the CSV are exact (lerobot's K/M-rounded step no longer overwrites them).
Rollout: copy `pretrained_model/` to the laptop; ACT at `n_action_steps` 25–30; SmolVLA checkpoints chosen by robot trials.

## Open issues / notes

- **Stale marker when the target is pushed (seen 30 Nov, ACT-White-VP step 17 967, `tools/test_policy.py`).**
  Light, flat items (`stained_paper`, `paper_receipt`) get pushed by the gripper during the approach; the marker stays
  at the clicked start position, so the policy keeps going to the empty spot and never re-grasps the moved item.
  Cause: in training the marker is drawn once at the first-frame label and held fixed for the episode
  (`make_marked_dataset.py`), and the demos contain almost no pushes or re-grasps. The policy follows the marker,
  not the item, and has no recovery behaviour; a smaller `--n-action-steps` does not help because the marker is stale.
  Options: (1) count it as a failed attempt and retry with a new snapshot + click (available now; log it as a retry);
  (2) runtime marker tracking: follow the item near the marker while it is on the mat, freeze once the gripper
  closes (keeps the training meaning "marker on the item"; risk: the arm hides the item, so only small high-confidence
  moves; must then be the rule in the final evaluation and described in the paper); (3) record push/re-grasp demos
  with a moving marker (needs retraining; not before the deadline). For the paper: report as its own failure
  category (target displaced before grasp), per item, since it depends on item weight and shape.
  **Implemented 30 Nov (option 2 + retry): `marker_track.py`, used by `tools/test_policy.py`.** `MarkerTracker`
  template-matches a 49×49 patch around the marker every 3 frames (search radius 30 px), moves the marker only on a
  confident match (score ≥ 0.75, ≥ 3 px, arm not covering the patch per `segment.arm_mask`), and freezes it once the
  gripper has opened (> 8) and then closed 3 below its peak (absolute drop: thick items stop the gripper at ~20 of
  ~30). `ProgressMonitor` ends the attempt when the arm has left the start pose (> 40°) and is back (< 15°) for 1 s:
  `no_progress` if the target is still under the marker, else `returned` (SIGINT = rollout's clean stop). After each
  attempt `locate` searches the target in a new snapshot (±120 px); still there → retry with the marker re-placed
  (window opens pre-filled), up to `--max-attempts` (3); each attempt → `logs/test_policy_attempts.csv`.
  Offline check on 24 recorded episodes (b1–b3, every 15th; no intentional pushes): frozen at the grasp in 24/24,
  marker moved > 5 px in 8 (6–31 px), all in the last second before the grasp while the open gripper surrounds and
  nudges the item; the marker stays on the item. First version (fraction-of-peak freeze, move threshold 0.6)
  followed lifted thick items up to 123 px and slid onto the gripper on half-hidden items; fixed by the absolute
  gripper drop and the separate 0.75 move threshold. Per-frame cost 0.3 ms mean (p99 2.7 ms). Not yet tried on the
  robot. For the paper: the run-time rule (marker follows the target until the grasp, ≤ 3 attempts) must be the same
  for every method; `--no-track` / `--no-early-stop` give the old fixed-marker behaviour for an ablation.
- **No motion: arm stays near the start pose (seen 30 Nov, ACT-White-VP step 17 967).** One attempt did nothing for
  25 s; the next one, on another item, ran normally. Timing was fine (29.9 Hz, 0 late ticks; the single 260 ms
  inference was the first-call GPU warm-up). Likely cause: ACT is memoryless (current images + joint state only),
  and in training "arm at home + marker on empty mat" is the end of an episode (the marker stays at the picked
  item's old spot while the arm returns and rests). A click that misses a small/thin item, or an item that moved
  after the snapshot, shows exactly that state, so the policy "thinks" the pick is done. Mitigation: click the item
  centre, re-snapshot (`r`) if anything moved; the planned re-mark step (detect the item, place the marker on it)
  removes the human error. Paper: failure category "no motion (marker not on an item)".
- **Reach–return loop on an unseen item (seen 30 Nov, ACT-White-VP step 17 967).** The arm repeatedly reached towards
  the unseen item, returned to the start pose and reached again until the 25 s limit. Cause: no grasp (shape/size
  never seen in training), and ACT cannot tell the outbound reach from the return trip by phase, only by what it
  sees: empty gripper away from home looks like the return after a place, so it goes home; at home with the marker
  still on an item it looks like an episode start, so it reaches again. Not a token/sequence issue (ACT predicts a
  100-step chunk from the current observation, 30 executed). A smaller `--n-action-steps` does not fix a missing
  grasp. Mitigation: the run loop should end an attempt early when the arm is back home with the target still on the
  mat (no progress), then re-mark/retry or give up, with the same attempt limit for every method. Paper: failure
  category "repeated reach without grasp", reported separately for seen vs unseen items (expected ACT
  generalization limit, compare with SmolVLA-VP / DiT on the same scenes).
- **Scene camera settings change by themselves + white balance mismatch (1 Dec). Details: `CAMERA_NOTES.md`,
  last two sections.** (1) USB autosuspend (`power/control = auto`, 2 s) suspends idle cameras; a failed wake-up
  resets the device (kernel: `reset_resume error -5`, 20:54 and 22:25), and the scene camera falls back to auto
  white balance, gain 0 and 60 Hz, while manual exposure survives, so `record_batch.py`'s exposure-only check passes
  silently. Fix: power/control = on (udev rule, sudo; commands in CAMERA_NOTES.md), then `--fixed`; still to do:
  check every stored control before each episode/attempt. (2) The room has one lamp; the colour difference between
  b1 s00–s02 (blue/red 0.65) and the other 342 episodes (0.41) comes from the camera, not the light. The same
  `--fixed` (4700 K) gave blue/red 0.68 at ~22:19 and 0.43 at 22:25 with identical reported controls: the Brio
  sometimes doesn't apply the written white balance. (An earlier reading, "store ~5650 K", was wrong and is withdrawn.)
  The DIFFERENT LIGHTING warning at 22:19 was correct and was overridden by eye; caps failed with a centre
  click then and worked after the 22:25 `--fixed`. Rule: judge by the image; never accept DIFFERENT LIGHTING.
  Rollouts on 1 Dec before 22:25: keep separate. `--fixed` now re-applies the white balance and verifies the mat
  colour; `test_policy.py` checks the colour before every attempt.
- **Tracker fixes (1 Dec, after the first robot attempts): freeze rule + "is the item still there" check.**
  Attempts log (22 attempts, 30 Nov–1 Dec): the marker moved in 1; it froze in 14, 13 of which left the item on the
  mat (the gripper closed in the air: jittery SmolVLA/ACT gripper); and the user saw successful places reported as
  "target still on the mat". Offline on all 360 recorded episodes (first frame = item there, last frame = placed):
  the old post-attempt rule (`locate` template score >= 0.6, 120 px) called **211 of 360 placed items present**.
  Placed items scored up to 0.95 and untouched ones down to 0.66, so no threshold works. A wrong match was often
  the bin edge, the mat's back edge or another item, up to 120 px away.
  Changes in `marker_track.py`:
  (1) `presence()`: the clicked item's own pixels (colour different from the mat, connected to the click, within
  45 px; a lower colour threshold for low-contrast items: metal cap, nail clippers, brown carton) must still differ
  from the mat **and** keep their first-snapshot colour. Without the own-colour test, the white arm over the spot
  counted as the item, because `segment.arm_mask` misses parts of the arm. `target_present()` uses `locate`'s
  position only for a strong match (>= 0.8) on the mat within 80 px, else the tracked point. Masks under 60 px
  fall back to a strict template match (>= 0.93).
  Result on 360 episodes: placed called present **1** (was 211), still-there called gone **2**. The thresholds were
  set on this same data (no held-out set), so expect slightly worse results on the robot.
  (2) Freeze rule (fix A): the marker still freezes when the gripper closes. If the gripper re-opens (+5 above its
  lowest value) and the item is still there (presence >= 0.75), the close wasn't a grasp, so tracking resumes.
  Otherwise the marker stays frozen for good. Rejected first: freezing only while the arm covers the marker (the
  arm mask covers a median 0 % of the patch at the real grasp: oblique camera).
  Result on 360 episodes: froze at the grasp 360/360; 3 un-freezes, all the operator re-opening before the real
  grasp (item still there, re-frozen at the grasp); 0 false un-freezes after a release.
  `test_policy.py` uses `target_present` for the post-attempt decision and for the early-stop reason
  (`no_progress`/`returned`). New log columns: `freezes`, `unfreezes`, `presence_after`. Offline checks:
  `tools/check_presence_offline.py`, `tools/check_tracker_offline.py`. **Attempts logged before 1 Dec ~22:00 used
  the old rules; don't pool them with later ones.** Not yet tried on the robot. Fix B (blob tracking during the
  attempt) is still open.
- **Shaking near the start pose when the item lies next to the bin wall (seen 1 Dec, SmolVLA-VP 6846; user
  report).** With the item close to the bins' right-hand wall (bins on the left of the mat), the arm makes small
  back-and-forth moves around the start pose and doesn't reach. The likely main cause is sparse training data:
  the mat's left edge (= bin wall) is at x ≈ 216→208 px in the scene image (`config/mat_region.json`), and of the
  360 training targets (`labels/b1-3_targets.csv`) only **2** had their centre < 40 px from it, **16** < 60 px
  (11 white / 5 black, ≤ 4 per item), 67 < 80 px; target x ranged 241–480, 5th percentile 274. Per bin-specific
  ACT that is ~5–11 demos for the whole region. With the marker there, the first actions the policy has to commit
  to from the start pose are poorly supported. ACT (L1 regression) then outputs a small average move; SmolVLA
  samples each new chunk from noise, so consecutive chunks point in different directions and the arm goes back
  and forth near home (the sync pause and jump at each chunk boundary makes it look worse). It overlaps with the
  "arm at home + marker" end-of-episode ambiguity above. Untested contributions: within 28 px of the wall
  the marker ring overlaps the transparent bin edge (an image never seen in training), and a pick next to the wall
  may need a different gripper approach than the demos show.
  Not confirmed on the robot yet: the attempts log has no coordinates for the near-wall runs. Check: log the click
  point (`start_x`), the distance to the wall, `max_joint_dist` and `marker_moves`; compare with the same item
  ≥ 100 px from the wall. Mitigation for the evaluation: keep test placements inside the training spread (≥ 80 px
  from the wall, i.e. x ≳ 290) for the main results, and report near-wall placements as a separate
  out-of-distribution category for every method. Fix, if needed: record ~20–30 near-wall episodes (batch 4) and
  fine-tune.

- **Decision (29 Nov, user):** [Correction 1 Dec: probably not daylight; the Brio
  sometimes doesn't apply its stored white balance, see CAMERA_NOTES.md "Same settings, different colour"] continue batch 1 under the current (daylight, warmer: B/G/R −22/+4/+19 % vs scenes s00–s02) lighting rather than waiting for night light; record ~120 extra episodes later if it causes problems. Consequences to handle: lighting per scene is measurable from `labels/refs/vp_b1/*.png` (log it in the analysis); keep `--fixed` camera settings; evaluate every method under the same, training-covered light; give batch 2 a similar night/day mix; enable `--dataset.image_transforms.enable=true` (ColorJitter: brightness/contrast/saturation/hue) in all training runs.

- **Batch 3 DONE (29 Nov 22:18 → 30 Nov 00:43): 120/120 episodes, 40 736 frames, 731 MB, `check_batch` 0 errors, 2 warnings** (scene repeats ep 52: 20.6 %, ep 59: 24.1 %; both spread through the episode, never 2 repeats in a row, so at most one 33 ms-old image at a time; kept). Log = schedule; all ok, 0 timeouts; fps median 29.9 (min 29.1, ep 43); duration 7.6–27.7 s (median 10.8; ep 71 > 25 s); wrist repeats median 2.7 % (max 4.4 %); every episode's first/last frame decodes. Lighting: B/G/R ≈ 81–84/149–155/199–207, same as batch 2; s18 ~8 % darker (74/142/190). **Total: 360 episodes.**
- **Batches 3–4 prepared (29 Nov, 22:xx):** the user allowed `--batch 3/4` in `record_batch.py`; `check_batch.py` now accepts 1–4. `schedule/batch3.csv`, `batch4.csv` come from `make_schedule.py --batches 4` (seed 2027), which reproduces batch1/2.csv byte for byte, so the recorded data stays aligned; balance report in `schedule/report_4batches.txt` (each batch: 5 W / 5 B per item, 3/3 per scene, co-occurrence 4–5; over 4 batches 17–19). Original `report.txt` kept. Fake-hardware run of batch 3 OK; tests 6/6 pass.
- **Batch 2 DONE (29 Nov 17:27 → 20:02): 120/120 episodes, 39 221 frames, 702 MB, `check_batch` 0 errors, 1 warning** (ep 113 at 28.9 fps, harmless). Log = schedule row by row; all ok, 0 timeouts; fps median 29.9; duration 7.3–22.0 s (median 10.4); start delay median 1.5 s; every episode's first/last frame decodes. Wrist repeats median 2.6 % (max 4.5 %); scene repeats median 0 %, 27 episodes > 5 % (max 18.3 %, ep 65), same pattern as batch 1. Lighting: all 20 scenes B/G/R ≈ 79–87/146–155/194–205, i.e. within ~4 % of batch-1 s03–s19; only batch-1 s00–s02 (18 episodes) has the other (bluer) light. **Total: 240 episodes.** Still to do by the user: watch episodes (checklist J3), back up both batches (J4).
- **Batch 1 DONE (29 Nov 01:19 → 16:31): 120/120 episodes, 48 681 frames, 866 MB, `check_batch` OK.** Sidecar = schedule row by row; all 120 status ok, 0 timeouts; fps 29.1–29.9 (median 29.9); duration 8.6–27.9 s (median 12.2); motion-start delay median 1.6 s. Every episode's first/last frame decodes. Wrist repeats median 2.5 % (max 5.0 %). **Scene repeats median 0 % but 34 episodes > 5 % (max 17.4 %, ep 49)**: in ep 49 the repeats are spread every ~6–8 frames mid-episode (scene camera briefly ~26 fps), not one stall. Probably the 30 ms manual exposure being close to the 33.3 ms frame time; check before batch 2. Lighting from the empty-mat photos: s00–s02 night (B/G/R ≈ 116/155/181), s03–s19 daylight (≈ 86/155/206, s12 slightly darker) → 18 night / 102 day episodes.
- Batch 1 (29 Nov, earlier): 18/120 episodes (scenes s00–s02), check OK. Before resuming, the scene camera had lost its settings and the room was darker (mat brightness 62 vs 149 with the batch-1 values). Added `camera_check.py --fixed` + `config/scene_camera.json` (exposure 300, gain 115, 4700 K) so every session of a batch uses identical settings and is checked against the empty-mat photos.

- Repeated frames / wrist frame drops: documented and fixed in `CAMERA_NOTES.md` (verify in the next dry run).
- Bins fixed (29 Nov): white = NEAR box (front-left), black = FAR box (back-left); `hw.BIN_LOCATION`, shown in every pick banner. Deviates from the spec's "white left / black right"; describe the actual layout in the paper.
- Intake mat (29 Nov, final): light-brown cardboard board; its fold lines mark the placement area. No seen item is brown (folded_carton and paper_bag aren't), so contrast is fine. Black and white mats were tried first (black: wrist frame drops and low contrast for dark items; white: low contrast for white items). Cameras re-locked on this mat (scene 30 ms, gain 115).
- Before batch 1: one fixed home pose (ep 0 of the dry run started from the folded rest pose, eps 1–5 from a raised pose), stable lighting (daylight changes brightness under the locked exposure).

- Scene snapshot (28 Nov): no intake mat yet; both boxes are on the left and transparent (spec: white bin left, black bin right); the camera looks obliquely and the arm covers the lower right. Re-check with `camera_check.py` once the workspace is final.
- Calibration: `so101_follower_std` / `so101_leader_std` exist (copied 28 Nov from the checked `ga1nang_*_0` files); full backup in `~/.cache/huggingface/lerobot/calibration_backup_2026-11-28/`. The recorder connects with `calibrate=False` and stops on a mismatch instead of recalibrating.
- Superseded, kept untouched: `../collect.sh`, `../items.csv`, `../PLAN.md`, `../datasets/waste_b1_paper_receipt/` (0 episodes).
- Stray test dataset `~/.cache/huggingface/lerobot/ga1nang/` from an earlier session: user to delete.
