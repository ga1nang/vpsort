"""Test a trained vpsort policy on the real SO-101 (manual target, no router yet).

  uv run --no-sync python vpsort/tools/test_policy.py --policy models/act_white_vp/<step>/pretrained_model

Per pick:
1. A scene snapshot opens: click the item to pick (marker previewed), Enter = go, r = new snapshot, q = quit.
   Policies that read the task text (SmolVLA, Multi-Task DiT) also get a White / Black bin choice in the window
   (keys w / b); it sets the task string for that pick. ACT / Diffusion: the bin is the checkpoint you load.
2. lerobot-rollout runs the policy (up to --duration s). Every scene frame gets the marker (markers.draw_marker, as in
   training). The marker FOLLOWS the target (marker_track.MarkerTracker: template matching around the marker every
   3 frames, small confident moves only, held while the arm covers it) until the gripper closes for the grasp, then
   stays fixed as in training. --no-track keeps it fixed at the click (the old behaviour).
3. Progress check (marker_track.ProgressMonitor): once the arm has gone out and is back at its start pose for 1 s the
   attempt ends early, "no_progress" if the target is still under the marker, "returned" otherwise.
4. After the attempt a new snapshot looks for the target near its last position (marker_track.locate). Still on the
   mat -> retry: the window reopens with the marker re-placed on it (adjust by clicking, Enter = retry, s = give up);
   up to --max-attempts. Not found -> you enter the outcome.
Every attempt is logged to vpsort/logs/test_policy_attempts.csv. Keep a hand on the power switch.
Nothing is recorded as a dataset; LeRobot itself is not changed (the robot that rollout builds is wrapped).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402
from markers import draw_marker  # noqa: E402
from marker_track import MarkerTracker, ProgressMonitor, locate  # noqa: E402

LOG = hw.PROJECT / "logs" / "test_policy_attempts.csv"

WINDOW = "vpsort test: click the target"


def snapshot() -> "cv2.Mat":
    cap = cv2.VideoCapture(hw.CAMERA_PATHS["scene"], cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*hw.FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, hw.WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hw.HEIGHT)
    frame = None
    for _ in range(15):  # let exposure settle, keep the last frame
        ok, f = cap.read()
        frame = f if ok else frame
    cap.release()
    if frame is None:
        raise SystemExit("could not read the scene camera (run vpsort/tools/camera_check.py --fixed after a replug)")
    return frame  # BGR


TASKS = {"white": "Pick the marked item and place it in the white bin",
         "black": "Pick the marked item and place it in the black bin"}  # exact training task strings
LANGUAGE_POLICIES = {"smolvla", "multi_task_dit"}  # one model for both bins, chosen by the task text


def task_bin(task: str) -> str | None:
    return next((b for b, t in TASKS.items() if t == task), None)


def pick_point(initial: tuple[float, float] | None = None, frame_rgb=None, note: str = "", bin_choice: str | None = None):
    """Tkinter window (the venv's OpenCV is headless): click = place marker, Enter = go, r = retake, q/s = stop.

    bin_choice ("white"/"black") adds a bin selector (radio buttons, keys w / b) preset to that bin.
    Returns (point, unmarked RGB frame, bin or None) or None."""
    import tkinter as tk

    from PIL import Image, ImageTk

    frame = cv2.cvtColor(snapshot(), cv2.COLOR_BGR2RGB) if frame_rgb is None else frame_rgb
    state = {"frame": frame, "point": initial, "go": False}
    root = tk.Tk()
    root.title(WINDOW)
    canvas = tk.Canvas(root, width=hw.WIDTH, height=hw.HEIGHT, highlightthickness=0)
    canvas.pack()
    label = tk.Label(root, text=(note + "   " if note else "") + "click the item   |   Enter = go   r = new snapshot   "
                     "q/s = stop")
    label.pack()
    bin_var = tk.StringVar(root, value=bin_choice or "")
    if bin_choice is not None:
        row = tk.Frame(root)
        row.pack(pady=4)
        tk.Label(row, text="bin:", font=("TkDefaultFont", 12, "bold")).pack(side="left")
        for b, colour in (("white", "#f2f2f2"), ("black", "#404040")):
            tk.Radiobutton(row, text=f"{b.capitalize()} ({b[0]})", variable=bin_var, value=b, indicatoron=False,
                           width=10, font=("TkDefaultFont", 12, "bold"), selectcolor="#7ec87e",
                           bg=colour, fg="black" if b == "white" else "white").pack(side="left", padx=4)
        root.bind("w", lambda _e: bin_var.set("white"))
        root.bind("b", lambda _e: bin_var.set("black"))

    def redraw() -> None:
        img = state["frame"] if state["point"] is None else draw_marker(state["frame"], *state["point"])
        state["photo"] = ImageTk.PhotoImage(Image.fromarray(img))  # keep a reference
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=state["photo"])

    def click(e) -> None:
        state["point"] = (float(e.x), float(e.y))
        label.config(text=f"marker at ({e.x}, {e.y})   |   Enter = go   r = new snapshot   q = quit")
        redraw()

    def go(_e=None) -> None:
        if state["point"] is not None:
            state["go"] = True
            root.destroy()

    def retake(_e=None) -> None:
        state["frame"], state["point"] = cv2.cvtColor(snapshot(), cv2.COLOR_BGR2RGB), None
        redraw()

    canvas.bind("<Button-1>", click)
    root.bind("<Return>", go)
    root.bind("<KP_Enter>", go)
    root.bind("r", retake)
    root.bind("q", lambda _e: root.destroy())
    root.bind("s", lambda _e: root.destroy())
    redraw()
    root.mainloop()
    return (state["point"], state["frame"], bin_var.get() or None) if state["go"] else None


_ORIGINAL_MAKE_ROBOT = None


class Attempt:
    """State of one attempt, shared with the robot wrapper (runs inside lerobot-rollout's loop)."""

    def __init__(self, tracker: MarkerTracker | None, point, track: bool, early_stop: bool):
        self.tracker, self.point, self.track, self.early_stop = tracker, point, track, early_stop
        self.monitor = ProgressMonitor(fps=hw.FPS)
        self.stop_reason = "duration"
        self.frames = 0

    def on_observation(self, obs: dict) -> dict:
        self.frames += 1
        if self.point is not None:
            raw = obs["scene"]
            if self.track and self.tracker is not None:
                self.point = self.tracker.update(raw, obs.get("gripper.pos"))
            obs["scene"] = draw_marker(raw, *self.point)
        if self.early_stop and self.stop_reason == "duration" and self.monitor.update(obs):
            # colour check on the raw frame, not the template score (that rated empty mat as the item)
            visible = self.tracker.target_present(raw)[2] if self.tracker is not None and self.point else False
            self.stop_reason = "no_progress" if visible else "returned"
            print(f"\n>>> arm back at the start pose: {self.stop_reason}, ending the attempt")
            os.kill(os.getpid(), signal.SIGINT)  # rollout's handler: first signal = clean stop (no exit)
        return obs


def install_marker(attempt: Attempt) -> None:
    """Wrap the robot that lerobot-rollout builds so its scene frames go through `attempt` (re-installable)."""
    global _ORIGINAL_MAKE_ROBOT
    import lerobot.rollout.context as rollout_context

    if _ORIGINAL_MAKE_ROBOT is None:
        _ORIGINAL_MAKE_ROBOT = rollout_context.make_robot_from_config
    original = _ORIGINAL_MAKE_ROBOT

    def make_robot(cfg):
        robot = original(cfg)
        get_obs = robot.get_observation
        robot.get_observation = lambda *a, **k: attempt.on_observation(get_obs(*a, **k))
        return robot

    rollout_context.make_robot_from_config = make_robot


def check_colour(frame_rgb, args, where: str) -> dict:
    """Scene image vs the training photos (camera_check.colour_check). Stops the session on a mismatch: on 1 Dec
    a blue image (camera reset / white balance not applied) made centre-clicked caps fail. Returns log fields."""
    from camera_check import colour_check, colour_text

    ok, now, ref, diff = colour_check(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    fields = {"mat_b": round(now[0]), "mat_g": round(now[1]), "mat_r": round(now[2]), "colour_ok": ok}
    if not ok:
        msg = f"{where}: scene camera {colour_text(now, ref, diff)}: DIFFERENT FROM THE TRAINING IMAGES"
        if not args.no_colour_check:
            raise SystemExit(msg + "\nRun  uv run --no-sync python vpsort/tools/camera_check.py --fixed  (replug first "
                             "if it fails), then start again. (--no-colour-check overrides; logged.)")
        print("WARNING " + msg + " (--no-colour-check: continuing, logged as colour_ok=False)")
    return fields


def log_attempt(row: dict) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    fields = list(row)
    if LOG.exists():
        with open(LOG, newline="") as f:
            r = csv.DictReader(f)
            rows, old = list(r), list(r.fieldnames or [])
        fields = old + [k for k in row if k not in old]
        if fields == old:  # same columns: append
            with open(LOG, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            return
    with open(LOG, "w", newline="") as f:  # new file, or new columns (e.g. "task"): rewrite with the wider header
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows([*rows, row])


def rollout_argv(args, task: str | None = None) -> list[str]:
    cams = {k: {"type": "opencv", "index_or_path": p, "width": hw.WIDTH, "height": hw.HEIGHT, "fps": hw.FPS,
                "fourcc": hw.FOURCC} for k, p in hw.CAMERA_PATHS.items()}  # fmt: skip
    argv = [
        "lerobot-rollout",
        "--strategy.type=base",
        f"--policy.path={args.policy}",
        "--policy.device=cuda",
        "--robot.type=so101_follower",
        f"--robot.port={hw.FOLLOWER_PORT}",
        f"--robot.id={hw.FOLLOWER_ID}",
        f"--robot.cameras={json.dumps(cams)}",
        f"--fps={hw.FPS}",
        f"--duration={args.duration}",
        f"--task={task or args.task}",
        "--play_sounds=false",
    ]
    if args.n_action_steps:
        argv.append(f"--policy.n_action_steps={args.n_action_steps}")
    # SmolVLA was trained with scene/wrist renamed to its camera1/camera2 inputs (vptrain.SMOLVLA_ARGS); rollout
    # needs the same map, else lerobot-rollout stops with "Visual feature mismatch"
    inputs = json.loads((Path(args.policy) / "config.json").read_text()).get("input_features", {})
    if "observation.images.camera1" in inputs:
        argv.append('--rename_map={"observation.images.scene": "observation.images.camera1", '
                    '"observation.images.wrist": "observation.images.camera2"}')
    if getattr(args, "rtc", False):
        # policy runs in a background thread (no pause per chunk); guided RTC makes each new chunk continue the
        # running one (no jump). The marker is still drawn in the control loop's get_observation, as with sync.
        argv += ["--inference.type=rtc", f"--inference.rtc.execution_horizon={args.rtc_horizon}",
                 f"--inference.queue_threshold={args.rtc_queue}"]
    if args.display:
        argv.append("--display_data=true")
    return argv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, required=True, help="the checkpoint's pretrained_model folder")
    ap.add_argument("--duration", type=float, default=25.0, help="seconds per attempt (episodes were 7-28 s)")
    ap.add_argument("--n-action-steps", type=int, default=30, help="ACT: actions executed per 100-step chunk")
    ap.add_argument("--point", default=None, help="X,Y marker position in the 640x480 scene image (skips clicking)")
    ap.add_argument("--no-marker", action="store_true", help="end-to-end policy (act_mono): no marker")
    ap.add_argument("--task", default="Pick the marked item and place it in the white bin",
                    help="task text (SmolVLA / DiT: also the bin preset in the window; ACT, Diffusion ignore it)")
    ap.add_argument("--display", action="store_true", help="show the camera streams in rerun")
    ap.add_argument("--no-track", action="store_true", help="keep the marker fixed at the click (no following)")
    ap.add_argument("--no-early-stop", action="store_true", help="always run the full --duration")
    ap.add_argument("--max-attempts", type=int, default=3, help="attempts per pick (retry while the target stays)")
    ap.add_argument("--item", default="", help="item name, only for the log (e.g. stained_paper)")
    ap.add_argument("--no-colour-check", action="store_true",
                    help="don't stop when the scene colour differs from the training images (still logged)")
    ap.add_argument("--rtc", action="store_true", help="real-time chunking (SmolVLA): no pause/jump between chunks")
    ap.add_argument("--rtc-horizon", type=int, default=10, help="RTC: actions of the running chunk to blend into")
    ap.add_argument("--rtc-queue", type=int, default=30, help="RTC: request a new chunk when this many are left")
    args = ap.parse_args()
    if not (args.policy / "config.json").exists():
        raise SystemExit(f"{args.policy} has no config.json: pass the checkpoint's pretrained_model folder")
    cfg = json.loads((args.policy / "config.json").read_text())
    print(f"policy {cfg.get('type')} from {args.policy}; inputs {list(cfg.get('input_features', {}))}")
    bin_choice = None
    if cfg.get("type") in LANGUAGE_POLICIES:
        bin_choice = task_bin(args.task)
        if bin_choice is None:
            print(f"--task is not one of the training tasks ({list(TASKS.values())}); no bin selector, using it as is")
        else:
            print("bin selector on: choose White / Black in the click window (keys w / b)")

    from lerobot.scripts.lerobot_rollout import main as rollout_main

    pick_no = 0
    while True:
        pick_no += 1
        if args.no_marker:
            point, first = None, None
            input("Set up the scene, Enter = go: ")
            colour = check_colour(cv2.cvtColor(snapshot(), cv2.COLOR_BGR2RGB), args, f"pick {pick_no}")
        elif args.point:
            point = tuple(float(v) for v in args.point.split(","))
            first = cv2.cvtColor(snapshot(), cv2.COLOR_BGR2RGB)
        else:
            got = pick_point(bin_choice=bin_choice)
            if got is None:
                return
            point, first, chosen = got
            bin_choice = chosen or bin_choice  # remembered for the next pick
        if first is not None:
            colour = check_colour(first, args, f"pick {pick_no}")
        task = TASKS[bin_choice] if bin_choice else args.task
        for attempt_no in range(1, args.max_attempts + 1):
            tracker = MarkerTracker(first, point) if point is not None else None
            att = Attempt(tracker, point, track=not args.no_track, early_stop=not args.no_early_stop)
            print(f"pick {pick_no}, attempt {attempt_no}: " + (f"marker at {point}" if point else "no marker")
                  + (f", {bin_choice} bin" if bin_choice else ""))
            install_marker(att)
            sys.argv = rollout_argv(args, task)
            t0 = time.time()
            try:
                rollout_main()
            except SystemExit as e:
                if e.code not in (0, None):
                    print(f"rollout ended with {e.code}")
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "policy": str(args.policy), "item": args.item,
                   "pick": pick_no, "attempt": attempt_no, "track": not args.no_track,
                   "start_x": point[0] if point else "", "start_y": point[1] if point else "",
                   "end_x": f"{att.point[0]:.1f}" if att.point else "", "end_y": f"{att.point[1]:.1f}" if att.point else "",
                   "marker_moves": len(tracker.moves) if tracker else 0, "frozen_at_grasp": tracker.frozen if tracker else "",
                   "freezes": tracker.freezes if tracker else "", "unfreezes": tracker.unfreezes if tracker else "",
                   "stop": att.stop_reason, "seconds": round(time.time() - t0, 1),
                   "max_joint_dist": round(att.monitor.max_dist, 1), "task": task,
                   "inference": "rtc" if args.rtc else "sync", **colour}  # fmt: skip
            if tracker is None:
                row.update(found_after="", score_after="", outcome=input("outcome (s=success, f=fail, d=dropped): "))
                log_attempt(row)
                break
            snap = cv2.cvtColor(snapshot(), cv2.COLOR_BGR2RGB)
            # colour check: do the clicked item's pixels still differ from the mat? (template score alone called
            # 211 of 360 placed items "still there" on recorded episodes, the new check 2; marker_track.target_present)
            x, y, still_there, presence = tracker.target_present(snap)
            *_, score = locate(snap, tracker)
            row.update(found_after=still_there, score_after=round(score, 3), presence_after=round(presence, 2))
            if still_there and attempt_no < args.max_attempts:
                print(f"target still on the mat (presence {presence:.2f}, match {score:.2f}) at ({x:.0f}, {y:.0f}): retry")
                row["outcome"] = "retry"
                log_attempt(row)
                got = pick_point(initial=(x, y), frame_rgb=snap, bin_choice=bin_choice,
                                 note=f"RETRY {attempt_no + 1}/{args.max_attempts}: marker re-placed, check it")
                if got is None:
                    break
                point, first, chosen = got
                bin_choice = chosen or bin_choice
                task = TASKS[bin_choice] if bin_choice else args.task
                colour = check_colour(first, args, f"pick {pick_no}, retry {attempt_no + 1}")
                continue
            if still_there:
                print(f"target still on the mat after {attempt_no} attempts: failed")
                row["outcome"] = "fail"
            else:
                row["outcome"] = input("target left its spot. outcome (s=success, f=fail/elsewhere, d=dropped): ")
            log_attempt(row)
            break
        if input("Enter = next pick, q = quit: ").strip().lower() == "q":
            return


if __name__ == "__main__":
    main()
