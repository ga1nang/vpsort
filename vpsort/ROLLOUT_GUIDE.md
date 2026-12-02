# Rollout guide: testing trained policies on the SO-101

The script is `vpsort/tools/test_policy.py`. It wraps `lerobot-rollout`: you click the item, it draws the marker on
every scene frame, the policy picks and places the item, and the script retries if the item is still on the mat.
Nothing is recorded as a dataset.

All commands run from the repo root:

```bash
cd "/home/ga1nang/Career/interesting works/so-101-setup/lerobot"
```

---

## 1. Before you start (every session)

1. Power on the follower arm and plug in both cameras. The leader arm isn't needed.
2. After a reboot or replug, check the cameras:
   ```bash
   uv run --no-sync python vpsort/tools/camera_check.py --fixed
   ```
   It sets the scene white balance so the mat looks like the training photos, then checks the colour. It must
   end with `OK`. On **DIFFERENT FROM THE TRAINING IMAGES**, don't test: rerun (replug first if needed). Don't
   judge it by eye: a clearly blue image looked fine on screen on 1 Dec, and the caps then failed.
   `test_policy.py` repeats this check on every snapshot and stops if the colour is off (log columns
   `mat_b/g/r`, `colour_ok`).
3. Clear the mat. Put the bins in their usual places and the arm in its rest pose.
4. Keep a hand on the power switch.

Always use `uv run --no-sync`. A plain `uv run` re-syncs the venv and removes the installed extras.

---

## 2. Checkpoints

From Drive (`MyDrive/vpsort/ckpt/<run>/`), download the **highest step** folder. You only need its
`pretrained_model/`, not `training_state/`. Put it at:

| run | path on the laptop | bin |
|---|---|---|
| ACT-White-VP | `models/act_white_vp/017967/pretrained_model` | white only |
| ACT-Black-VP | `models/act_black_vp/<step>/pretrained_model` | black only |
| SmolVLA-VP | `models/smolvla_vp/006846/pretrained_model` | both: chosen in the window |
| ACT-Mono (if trained) | `models/act_mono/<step>/pretrained_model` | no marker: use `--no-marker` |
| Diffusion White/Black, Multi-Task DiT (if trained) | `models/<run>/<step>/pretrained_model` | Diffusion: per bin. DiT: both, chosen in the window |

The folder must contain `config.json`. The script stops with a message if it doesn't.

---

## 3. Commands

### ACT-White (items for the white bin)
```bash
uv run --no-sync python vpsort/tools/test_policy.py \
    --policy models/act_white_vp/017967/pretrained_model --item stained_paper
```

### ACT-Black (items for the black bin)
```bash
uv run --no-sync python vpsort/tools/test_policy.py \
    --policy models/act_black_vp/<step>/pretrained_model --item plastic_cap
```

### SmolVLA (both bins, one model)
```bash
uv run --no-sync python vpsort/tools/test_policy.py \
    --policy models/smolvla_vp/006846/pretrained_model --item stained_paper
```
- The click window shows **White (w)** and **Black (b)** buttons. Choose the bin for each pick. The selected one is highlighted green.
- The choice carries over to the next pick and to retries. It starts on White; add
  `--task "Pick the marked item and place it in the black bin"` to start on Black.
- The script handles the camera rename SmolVLA was trained with (`scene`→`camera1`, `wrist`→`camera2`) automatically.
- The first action takes a few seconds while the model loads and warms up.

### ACT-Mono (end-to-end, no marker)
```bash
uv run --no-sync python vpsort/tools/test_policy.py \
    --policy models/act_mono/<step>/pretrained_model --no-marker --item stained_paper
```
There's no click window. Set up the scene and press Enter.

`--item` only labels the log; it doesn't mark anything. Use the same item names as in the schedule, so results from
different policies can be compared.

---

## 4. One pick, step by step

1. **Click window.** It shows a scene snapshot.
   - Click the item to place the marker, a preview of what the policy will see.
   - For SmolVLA and DiT, choose the bin with the buttons or `w` / `b`.
   - **Enter** = go, **r** = new snapshot (e.g. after moving the item), **q** = quit.
2. **Attempt.** The policy runs for up to `--duration` seconds (25 by default).
   - The marker **follows** the item if the gripper pushes it. It **holds** while the arm covers the item and
     **freezes** once the gripper closes for the grasp, as in training.
   - When the arm has gone out and is back at its start pose for 1 s, the attempt **ends early**.
   - **Ctrl+C once** stops the attempt cleanly. Press it a second time only if the program hangs; that exits.
3. **Afterwards** a new snapshot looks for the item near its last marker position:
   - **Still on the mat:** the window reopens with the marker already re-placed on it.
     Check it, click to adjust if needed, then **Enter** = retry or **s** = give up.
     This repeats up to `--max-attempts` (3 by default); after the last attempt the pick counts as failed.
   - **Gone from its spot:** type the outcome: `s` = success (in the right bin), `f` = fail (wrong bin or elsewhere),
     `d` = dropped.
4. **Enter** = next pick, **q** = quit.

---

## 5. Options

| flag | default | effect |
|---|---|---|
| `--policy PATH` | required | the checkpoint's `pretrained_model` folder |
| `--item NAME` | empty | item name, only for the log |
| `--duration S` | 25 | seconds per attempt (training episodes were 7–28 s) |
| `--max-attempts N` | 3 | attempts per pick while the item stays on the mat |
| `--n-action-steps N` | 30 | actions run per predicted chunk. Lower (15) reacts faster but jitters more; higher is smoother. SmolVLA predicts 50 per chunk, ACT 100 |
| `--task TEXT` | white-bin text | SmolVLA/DiT: the starting bin. ACT/Diffusion: ignored |
| `--display` | off | shows the camera streams with the drawn marker in rerun |
| `--point X,Y` | — | sets the marker at this 640×480 pixel instead of clicking |
| `--no-marker` | off | end-to-end policies (ACT-Mono) |
| `--no-track` | off | keeps the marker fixed at the click (old behaviour) |
| `--no-early-stop` | off | always runs the full `--duration` |
| `--no-colour-check` | off | keep going when the scene colour differs from the training images (logged as `colour_ok=False`; such attempts don't count for the results) |
| `--rtc` | off | real-time chunking (SmolVLA): the next chunk is computed while the arm moves and continues the running one, so no ~200 ms pause and jump per chunk. Logged in the `inference` column |
| `--rtc-horizon N` / `--rtc-queue N` | 10 / 30 | RTC: blend length; new chunk requested when this many actions are left |

---

## 6. Results log

Every attempt adds a row to `vpsort/logs/test_policy_attempts.csv`. The columns:

| column | meaning |
|---|---|
| `time`, `policy`, `item`, `pick`, `attempt` | what ran |
| `task` | the instruction sent: which bin, for SmolVLA/DiT |
| `start_x/y`, `end_x/y`, `marker_moves`, `frozen_at_grasp` | where the marker started and ended, how often it followed the item, and whether it froze at the grasp |
| `stop` | `duration` = ran to the time limit; `no_progress` = arm came back with the item still there; `returned` = arm came back and the item had moved |
| `found_after`, `presence_after`, `score_after` | whether the item is still on the mat after the attempt: colour check (`presence_after` ≥ 0.5 = the item's own pixels are still there); `score_after` = template match, for reference only |
| `freezes`, `unfreezes` | how often the marker froze when the gripper closed, and how often that close turned out not to be a grasp (gripper re-opened, item still there, so tracking resumed) |
| `outcome` | `s` success / `f` fail / `d` dropped / `retry` |
| `seconds`, `max_joint_dist` | attempt length; how far the arm moved from its start pose (degrees) |

Quick success rate per policy:
```bash
../.venv/bin/python - <<'EOF'
import csv, collections
rows = [r for r in csv.DictReader(open("vpsort/logs/test_policy_attempts.csv")) if r["outcome"] != "retry"]
c = collections.defaultdict(collections.Counter)
for r in rows: c[r["policy"].split("models/")[-1].split("/")[0]][r["outcome"]] += 1
for p, k in c.items(): print(f"{p:20s} picks {sum(k.values()):3d}  success {k['s']:3d}  {dict(k)}")
EOF
```

---

## 7. Troubleshooting

| symptom | cause / fix |
|---|---|
| `Visual feature mismatch` | the policy expects other camera names. SmolVLA is handled automatically. For other models, check `inputs` in the first printed line: it should list `observation.images.scene` and `observation.images.wrist` |
| `has no config.json` | pass the `pretrained_model` folder itself, not the step folder |
| camera open fails or black image | run `camera_check.py --fixed`. Never put the wrist camera in manual exposure |
| arm stays near the start pose and doesn't move | a known failure (PROGRESS.md, open issues). Ctrl+C, re-place the item slightly differently, retry |
| arm reaches toward the item and back in a loop | known on unseen items: ACT has no memory of where it is in the task. Early stop ends the attempt; note it in the outcome |
| marker left on empty mat | the item was pushed: tracking should follow it. If it doesn't, `--display` shows the marker; re-click in the retry window |
| SmolVLA pauses between chunks | try `--n-action-steps 45` |
| arm shakes near the start pose when the item is close to the bin wall | very few training demos there (16 of 360 targets < 60 px from the wall; x < ~275 in the scene image). Move the item ≥ 80 px from the wall for the main tests; log near-wall placements as a separate category (PROGRESS.md, open issues) |
| CUDA out of memory | close other GPU programs (training, rerun). Only one policy runs at a time |

Known failure modes and their analysis are in `vpsort/PROGRESS.md` → open issues.
