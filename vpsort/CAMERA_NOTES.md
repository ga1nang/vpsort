# Camera notes: frame drops and exposure (29 Nov 2026)

## Problem

In the second dry run (6 episodes, black intake mat), the **wrist camera repeated 12–29 % of its frames**
(first dry run, before the mat: 3–7 %). A repeated frame means the camera delivered no new image before
the 30 Hz control loop read it again, so the camera was running below 30 fps.

| Dry run | Scene camera repeats | Wrist camera repeats |
|---|---|---|
| 1 (wooden table, 29 Nov 00:18) | 0–15 % | 3–7 % |
| 2 (black mat) | 0–7.6 % | **12–29 %** |

Source: per-episode `dup_scene_pct` / `dup_wrist_pct` in `vpsort/logs/<dataset>_episodes.csv`. The recorder
computes them by comparing each new camera frame with the previous one before encoding.

## Cause

1. **Wrist camera, auto exposure with `exposure_dynamic_framerate=1`** (the camera's default). In
   mid-episode the wrist camera looks almost only at the dark mat, so auto exposure lengthens past the
   33.3 ms frame time, and the camera lowers its frame rate to about 21–26 fps. Over a bright view it delivered
   30.2–30.5 fps.
2. **Baseline repeats, ~4 % (normal):** camera and control loop both run at 30 Hz without sync, so a read
   sometimes lands just before a new frame. Measured 3.8 % with the scene camera alone, at every exposure
   tried (25 and 33 ms; gain 87 or 120). The episode keeps its timing; one image is 33 ms old.
3. **Scene camera:** its power-line frequency was 60 Hz, but mains here is 50 Hz. With a manual exposure that is
   not a multiple of 10 ms, lamps can flicker from frame to frame. Not measurable at the time (frame-to-frame
   change < 0.4 grey levels at 20/25/30 ms), but fixed anyway.

Related pitfalls found on the way:
- The wrist camera's manual exposure scale (`exposure_time_absolute`, 50–10000) doesn't match its
  auto reading (reads 166 or 5000). Manual 166 gives a black image, and 5000 is about 0.5 s per frame,
  which broke the stream (OpenCV "latest frame is too old"). **Never put the wrist camera in manual exposure.**
- OpenCV can't set `exposure_dynamic_framerate` or `power_line_frequency`; `v4l2-ctl` (v4l-utils) can.
- Version 1 of `camera_check.py --lock` kept any manual exposure already set, instead of settling from auto.
  Fixed: it now switches to auto, settles for 4 s, then locks.

## Fix (`vpsort/tools/camera_check.py --lock`, needs v4l-utils)

| Setting | Scene (Brio 100) | Wrist (USB HD) |
|---|---|---|
| `power_line_frequency` | 1 (50 Hz) | 1 (50 Hz) |
| `exposure_dynamic_framerate` | 0 | **0** |
| `auto_exposure` | 1 (manual) | 3 (auto) |
| `exposure_time_absolute` | 10 ms multiple nearest the settled auto value, max 300 (30 ms, < 33.3 ms): black mat 300, white mat 200 | auto |
| gain | settled auto value (151 on 29 Nov) | auto |
| white balance | manual at the settled value (4820 K) | auto |

These settings persist when LeRobot reopens the camera; checked with `v4l2-ctl -C`, where OpenCV shows the
scene exposure as 303. They are **lost after a replug or reboot**. At start-up `record_batch.py` checks
them with `v4l2-ctl` and prints a warning if they're missing (tested both ways).
After the fix: scene 30.0 and wrist 30.3 distinct frames/s.

**Verified (dry run 3, 29 Nov, final light-brown mat):** wrist 1.6–3.5 % repeats, scene 0 %, i.e. at or below
the ~4 % baseline. `check_batch.py` warns above 20 %.

## Paper (methods, camera setup)

Both cameras recorded 640×480 MJPG at 30 fps. The scene camera used fixed manual exposure (30 ms on the final
light-brown intake mat) and white balance. The wrist camera used auto exposure with a fixed 30 fps frame rate (dynamic frame rate off).
Per-episode frame-repeat rates were logged during recording; the median was X % (fill in after batch 1).

## Update: white mat (29 Nov)

The mat was switched to white. Auto exposure settled at 20 ms, but the first lock forced 30 ms; the mat
area reached brightness 200, with one channel at 248/255 (no clipping, but little headroom for bright paper
items). The lock now uses the 10 ms multiple nearest the settled value (20 ms here). **Re-lock whenever the mat or
lighting changes.**

## Settings lost by themselves: USB autosuspend (1 Dec)

**Symptom.** Without anyone touching the camera (or after a replug), the scene image changed colour and
brightness. Found on 1 Dec, 22:2x, after the scene camera had been set with `camera_check.py --fixed`:

| control | stored (`config/scene_camera.json`) | after the reset |
|---|---|---|
| white balance | manual, 4700 K | **auto** (default) |
| gain | 115 | **0** (default) |
| power line frequency | 1 = 50 Hz | **2 = 60 Hz** |
| exposure | manual, 303 (30 ms) | manual, 303 (kept) |

**Cause.** Linux USB autosuspend. Both cameras had `power/control = auto` (delay 2 s): 2 s after the last program
closes the camera, the kernel suspends it (`runtime_status = suspended`). Some wake-ups fail and the kernel resets
the device; after that the camera is back at its defaults for most controls. Kernel log, 1 Dec:
`usb 3-3: reset high-speed USB device number 11` (20:54:37), `... number 12` + `uvcvideo 3-3:1.0: reset_resume
error -5` (22:25:04). There was also a full USB disconnect at 22:24:01 (`Failed to set UVC probe control : -71`,
then `USB disconnect`), during a white-balance sweep that opened and closed the camera repeatedly; it re-enumerated
by itself 7 s later. Cable or port problems can cause the same; watch for it.
The serial adapters (arms) were already `power/control = on`; only the cameras were affected.

**Why nothing warned.** `record_batch.py` (and `camera_check.py` without `--fixed`) check only that the scene camera
is on manual exposure. Exposure survives the reset, so the check passed while white balance and gain had changed.
`test_policy.py` checks nothing. A session can therefore run with different camera settings, with no warning.

**Fix (needs sudo, done by the user).**
```bash
# now (Brio = 3-3, wrist USB HD Camera = 3-1; check with: grep . /sys/bus/usb/devices/*/product)
echo on | sudo tee /sys/bus/usb/devices/3-3/power/control /sys/bus/usb/devices/3-1/power/control
# permanent (replug, reboot)
printf '%s\n' \
  'ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="046d", ATTR{idProduct}=="094c", ATTR{power/control}="on"' \
  'ACTION=="add", SUBSYSTEM=="usb", ATTR{idVendor}=="1e45", ATTR{idProduct}=="8022", ATTR{power/control}="on"' \
  | sudo tee /etc/udev/rules.d/99-vpsort-cameras.rules && sudo udevadm control --reload
```
Then `camera_check.py --fixed`. Check: `cat /sys/bus/usb/devices/3-3/power/control` → `on`.
Still to do: make `record_batch.py` / `test_policy.py` compare **every** stored scene control (white balance mode and
temperature, gain, power line, exposure) before each episode/attempt and stop on a mismatch.

## Same settings, different colour: the Brio does not always apply its white balance (1 Dec)

The room has **one lamp** (user, 1 Dec). Yet the mat colour differs strongly between recordings:

| images | mat B/G/R (median) | blue/red |
|---|---|---|
| b1 scenes s00–s02 (18 episodes, 29 Nov ~01:20) | 118/155/181 | 0.65 |
| b1 s03–s19, b2, b3 (342 episodes, incl. b3 at 22:18–00:43, lamp only) | ~83/153/205 | **0.41** |
| 1 Dec 22:19, `--fixed` (4700 K) | 120/153/178 | 0.67 |

White-balance sweep under the lamp, 1 Dec ~22:23 (exposure 30 ms, gain 115):

| white balance | 4700 K | auto (settled 4940 K) | 5500 K | 5600 K | 6500 K |
|---|---|---|---|---|---|
| mat B/G/R | 118/148/169 | 121/147/168 | 90/146/193 | 87/146/196 | 42/145/220 |
| blue/red | 0.70 | 0.72 | 0.47 | 0.44 | 0.19 |

**Corrected conclusion (1 Dec, ~23:00).** A first reading of this sweep was "the camera must have run near 5650 K
during the 342 warm episodes; store 5650 K". **That was wrong.** The same `camera_check.py --fixed` (stored 4700 K),
run twice 6 minutes apart, each after an autosuspend reset, gave two different colours while the camera reported the
same settings both times (manual, 4700 K, gain 115):

| `--fixed` run | reported | mat B/G/R (median) | blue/red | `compare_with_refs` |
|---|---|---|---|---|
| ~22:19 | manual 4700 K, gain 115 | 118/148/169 | 0.68 | DIFFERENT LIGHTING (accepted by eye: wrong) |
| 22:25 | manual 4700 K, gain 115 | 83/148/193 | 0.43 | OK vs b1, b2, b3 |

So **the white balance the Brio reports does not determine the colour it produces.** Most likely the camera
sometimes ignores the temperature written by `--fixed` (it is written in the same `v4l2-ctl` call that turns
auto WB off) and keeps whatever its auto white balance had settled on. In the sweep above every temperature was
written in a separate call after auto was off, so it took effect. 4700 K stays the stored value; what differs between
sessions is whether the camera applies it. This also explains the training data with one lamp and one stored value:
18 blue episodes (b1 s00–s02) and 342 warm ones. The 29 Nov "daylight" note in PROGRESS.md is wrong for the same
reason.
Robot observation, same evening: caps failed with a centre click under the blue image and were picked correctly
with a centre click after the 22:25 `--fixed` gave the training colour.
**Rules:** judge the scene camera by the image, not by the reported controls. Never accept DIFFERENT LIGHTING:
rerun `--fixed` (replug first if needed) until it says OK. `--fixed` now re-applies the white balance and checks the
mat colour itself, and `test_policy.py` checks it before every attempt (see below).
Consequence: rollouts on 1 Dec before 22:25 ran with blue or default-setting images; keep them apart from later
results. For the paper: the scene camera's colour was checked against the training photos before every attempt; the
18 blue episodes are a small colour variation inside the training set.
