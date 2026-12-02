"""Record one batch in schedule order into one LeRobot dataset (episode index == schedule row).

Between episodes the follower keeps following the leader and the screen shows what to do next.
Per episode:   key = arm  ->  recording starts when the leader moves  ->  (Right arrow) end
               ->  s = save  |  r = redo the same row.   During recording: Left arrow = redo, Esc = quit after this.
Before each scene: one key takes an empty-mat reference photo, then you place the scene's items.
Resumes automatically: the next row is the dataset's episode count.

Usage (from the lerobot folder). Data stays local in ./datasets/<name>; nothing is uploaded:
  uv run --no-sync python vpsort/tools/record_batch.py --batch 1
  uv run --no-sync python vpsort/tools/record_batch.py --batch 1 --dataset vp_test --max-episodes 6   # dry run
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import threading
import time
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402
from make_schedule import read_schedule  # noqa: E402

SIDECAR_COLUMNS = [
    "episode_index", "schedule_row", "scene_id", "pick_order", "target_item", "bin", "frames", "duration_s",
    "fps_effective", "loop_hz", "dup_scene_pct", "dup_wrist_pct", "start_wait_s", "timeout", "status",
    "recorded_at",
]  # fmt: skip

BOLD, INV, RESET = "\033[1m", "\033[7m", "\033[0m"
BIN_STYLE = {"white": "\033[1;30;47m", "black": "\033[1;37;40m"}


# ----------------------------------------------------------------------------------------------
# Terminal helpers
# ----------------------------------------------------------------------------------------------


class Keys:
    """Single-key input. Real mode reads one key from the TTY; test mode replays a script."""

    def __init__(self, script: list[str] | None = None) -> None:
        self.script = list(script) if script is not None else None

    @staticmethod
    def flush() -> None:  # drop keys typed while recording (arrows/letters also reach the terminal)
        try:
            import termios

            termios.tcflush(sys.stdin, termios.TCIFLUSH)
        except Exception:  # noqa: BLE001 - not a TTY
            pass

    def get(self, prompt: str, allowed: dict[str, str]) -> str:
        print(f"{BOLD}{prompt}{RESET} ", end="", flush=True)
        while True:
            if self.script is not None:
                if not self.script:
                    raise SystemExit("\n[test] key script exhausted")
                key = self.script.pop(0)
            else:
                key = self._read_tty_key()
            if key in allowed:
                print(key)
                return allowed[key]

    def _read_tty_key(self) -> str:
        import termios
        import tty

        self.flush()
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            ch = sys.stdin.read(1)
            # Ignore key auto-repeat / stuck keys: wait a moment, then drop every copy typed after the first.
            time.sleep(0.4)
            self.flush()
            if ch == "\x1b":  # swallow arrow-key escape sequences
                return "esc"
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
        return {"\n": "enter", "\r": "enter", " ": "space"}.get(ch, ch.lower())


def banner(lines: list[str], style: str = INV) -> None:
    width = max(64, *(len(s) + 4 for s in lines))
    print("\n" + style + " " * width + RESET)
    for s in lines:
        print(style + f"  {s}".ljust(width) + RESET)
    print(style + " " * width + RESET)


def spaced(text: str) -> str:
    return " ".join(text.upper())


# ----------------------------------------------------------------------------------------------
# Taps on the robot / teleop (no LeRobot changes needed)
# ----------------------------------------------------------------------------------------------


class ObsTap:
    """Wraps robot.get_observation: keeps the latest frames and counts repeated camera frames."""

    def __init__(self, robot, cam_keys) -> None:
        self._orig = robot.get_observation
        self.cam_keys = list(cam_keys)
        self.latest: dict = {}
        self._prev: dict[str, int] = {}
        self.dups: Counter = Counter()
        self.frames = 0
        self._lock = threading.Lock()
        robot.get_observation = self

    def reset(self) -> None:
        with self._lock:
            self.dups.clear()
            self.frames = 0

    def __call__(self):
        obs = self._orig()
        with self._lock:
            self.frames += 1
            for k in self.cam_keys:
                frame = obs[k]
                h = zlib.crc32(frame[::8, ::8].tobytes())
                if self._prev.get(k) == h:
                    self.dups[k] += 1
                self._prev[k] = h
                self.latest[k] = frame
        return obs


class MotionTrigger:
    """Wraps teleop.get_action: when armed, sets events['exit_early'] once any joint moves > threshold."""

    def __init__(self, teleop, threshold: float) -> None:
        self._orig = teleop.get_action
        self.threshold = threshold
        self.events: dict | None = None
        self._ref: dict | None = None
        teleop.get_action = self

    def arm(self, events: dict) -> None:
        self._ref, self.events = None, events

    def disarm(self) -> None:
        self.events = None

    def __call__(self):
        act = self._orig()
        if self.events is not None:
            if self._ref is None:
                self._ref = dict(act)
            elif max(abs(act[k] - self._ref[k]) for k in act) > self.threshold:
                self.events["exit_early"] = True
                self.events = None
        return act


class BackgroundTeleop:
    """Follower follows leader in a thread (nothing recorded) while the operator reads prompts."""

    def __init__(self, record_loop, **loop_kwargs) -> None:
        self._loop, self._kw = record_loop, loop_kwargs
        self._events: dict = {}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._events = {"exit_early": False}
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._loop(events=self._events, dataset=None, control_time_s=float("inf"), **self._kw)
        except Exception:
            logging.exception("background teleoperation stopped with an error")

    def stop(self) -> None:
        if self._thread is None:
            return
        self._events["exit_early"] = True
        self._thread.join()
        self._thread = None


# ----------------------------------------------------------------------------------------------
# Sidecar
# ----------------------------------------------------------------------------------------------


def sidecar_path(dataset_name: str) -> Path:
    return hw.PROJECT / "logs" / f"{dataset_name}_episodes.csv"


def read_sidecar(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def append_sidecar(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SIDECAR_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def schedule_fields(r: dict) -> dict:
    return {
        "schedule_row": r["episode_idx"], "scene_id": r["scene_id"], "pick_order": r["pick_order"],
        "target_item": r["target_item"], "bin": r["bin"],
    }  # fmt: skip


# ----------------------------------------------------------------------------------------------
# Main recording session
# ----------------------------------------------------------------------------------------------


def build_hardware(fake: bool):
    if fake:
        from fakes import FakeRobot, FakeTeleop

        return FakeRobot(), FakeTeleop()
    from lerobot.robots import make_robot_from_config
    from lerobot.teleoperators import make_teleoperator_from_config

    return make_robot_from_config(hw.robot_config()), make_teleoperator_from_config(hw.teleop_config())


def connect(device, label: str) -> None:
    """Connect without ever starting a calibration; one retry for the torque-on motor glitch."""
    for attempt in (1, 2):
        try:
            device.connect(calibrate=False)
            break
        except ConnectionError as e:
            print(f"!!! {label}: {e}")
            if attempt == 2:
                raise SystemExit(f"!!! {label} failed twice. Check the cables and the 12 V power, then rerun.") from e
            print("    retrying in 2 s ...")
            time.sleep(2)
    if not device.is_calibrated:
        device.disconnect()
        raise SystemExit(f"!!! {label}: motors do not match the calibration file. NOT recalibrating - stop and check.")


def run(args: argparse.Namespace) -> None:
    from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
    from lerobot.datasets import (
        LeRobotDataset,
        VideoEncodingManager,
        aggregate_pipeline_dataset_features,
        create_initial_features,
    )
    from lerobot.processor import make_default_processors
    from lerobot.robots.utils import start_episode
    from lerobot.scripts.lerobot_record import record_loop
    from lerobot.utils.cycle_timer import CycleTimer
    from lerobot.utils.feature_utils import combine_feature_dicts
    from lerobot.utils.keyboard_input import init_keyboard_listener
    from lerobot.utils.utils import init_logging, log_say
    from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

    init_logging()

    schedule = read_schedule(args.schedule or hw.PROJECT / "schedule" / f"batch{args.batch}.csv")
    name = args.dataset or f"vp_b{args.batch}"
    root = (args.datasets_dir or hw.DATASETS) / name
    side = args.sidecar or sidecar_path(name)
    refs = args.refs_dir or hw.PROJECT / "labels" / "refs" / name
    keys = Keys(args.script_keys.split(",") if args.script_keys else None)
    say = (lambda text: log_say(text, True)) if args.sounds else (lambda text: None)

    robot, teleop = build_hardware(args.fake_hardware)
    teleop_proc, robot_proc, obs_proc = make_default_processors()
    features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_proc, initial_features=create_initial_features(action=robot.action_features), use_videos=True
        ),
        aggregate_pipeline_dataset_features(
            pipeline=obs_proc, initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        ),
    )  # fmt: skip
    writer_kw = {
        "rgb_encoder": hw.rgb_encoder(),
        "image_writer_threads": 4 * len(hw.CAMERA_PATHS),
        "streaming_encoding": args.streaming_encoding,
    }
    if (root / "meta" / "info.json").exists():
        dataset = LeRobotDataset.resume(f"{hw.LOCAL_NAMESPACE}/{name}", root=root, **writer_kw)
        sanity_check_dataset_robot_compatibility(dataset, robot, hw.FPS, features)
    else:
        dataset = LeRobotDataset.create(
            f"{hw.LOCAL_NAMESPACE}/{name}", hw.FPS, root=root, robot_type=robot.robot_type, features=features,
            use_videos=True, **writer_kw,
        )  # fmt: skip

    # Episode index == schedule row. Reconcile the sidecar after a crash between save and log.
    n_saved, rows = dataset.num_episodes, read_sidecar(side)
    if n_saved == len(rows) + 1:
        r = schedule[n_saved - 1]
        append_sidecar(side, {"episode_index": n_saved - 1, **schedule_fields(r), "status": "recovered",
                              "recorded_at": datetime.now().isoformat(timespec="seconds")})  # fmt: skip
        print(f"!!! sidecar was missing episode {n_saved - 1}; rebuilt it from the schedule (status=recovered)")
    elif n_saved != len(rows):
        raise SystemExit(f"!!! dataset has {n_saved} episodes but {side} has {len(rows)} rows. Stop and check.")
    if n_saved >= len(schedule):
        print(f"Batch complete: {n_saved}/{len(schedule)} episodes in {root}")
        return
    stop_row = min(len(schedule), n_saved + args.max_episodes) if args.max_episodes else len(schedule)

    if args.display and not args.fake_hardware:
        init_visualization("rerun", session_name=f"record_{name}")
    loop_kw = {
        "robot": robot, "fps": hw.FPS, "teleop_action_processor": teleop_proc,
        "robot_action_processor": robot_proc, "robot_observation_processor": obs_proc, "teleop": teleop,
        "display_data": args.display and not args.fake_hardware,
    }  # fmt: skip
    connect(teleop, "leader arm")  # teleop first, so the follower isn't left idle (matches lerobot-record)
    connect(robot, "follower arm")
    warn_if_scene_unlocked(robot)
    tap = ObsTap(robot, hw.CAMERA_PATHS)
    trigger = MotionTrigger(teleop, args.start_threshold)
    background = BackgroundTeleop(record_loop, **loop_kw)
    background.start()

    print(f"\n{BOLD}Dataset {root}  |  {n_saved}/{len(schedule)} episodes done  |  next row {n_saved}{RESET}")
    first = True
    try:
        with VideoEncodingManager(dataset):
            i = n_saved
            while i < stop_row:
                r = schedule[i]
                n_scene = len(r["items_in_scene"].split(";"))
                n_scenes = len(schedule) // n_scene
                scene_no = int(r["scene_id"].split("-s")[1]) + 1
                if r["pick_order"] == 1:
                    banner([f"SCENE {scene_no}/{n_scenes}   ({r['scene_id']})", "",
                            "Clear the mat completely and put the arm at HOME."])  # fmt: skip
                    if keys.get("Mat empty, arm home?  Enter = take empty-mat photo   q = quit",
                                {"enter": "go", "space": "go", "q": "quit"}) == "quit":  # fmt: skip
                        break
                    time.sleep(0.3)
                    save_ref(tap, refs / f"{r['scene_id']}.png")
                    items = r["items_in_scene"].split(";")
                    banner([f"PLACE THESE {len(items)} ITEMS ON THE MAT:", ""] + [f"   - {x}" for x in items]
                           + ["", "Tight clutter is fine (nearly touching), but never stacked;",
                              "every item must be visible from the scene camera. Vary the angles."])  # fmt: skip
                    say(f"Scene {scene_no}. Place {len(items)} items.")
                    keys.get("Items placed?  Enter = continue", {"enter": "go", "space": "go"})
                elif first:
                    items = r["items_on_mat"].split(";")
                    banner(["RESUMING MID-SCENE " + r["scene_id"], "These items should be on the mat:", ""]
                           + [f"   - {x}" for x in items])  # fmt: skip
                    keys.get("Mat matches?  Enter = continue", {"enter": "go", "space": "go"})
                first = False

                # ---------------- one episode ----------------
                target, bn = r["target_item"], r["bin"]
                banner([f"Episode {i}  |  pick {r['pick_order']} of {n_scene}  |  {r['scene_id']}", "",
                        f"PICK:   {spaced(target.replace('_', ' '))}",
                        f"INTO:   {spaced(bn)}  BIN   = {hw.BIN_LOCATION[bn]}"], BIN_STYLE[bn])  # fmt: skip
                say(f"{target.replace('_', ' ')}, {bn} bin")
                if keys.get("Hands on the leader?  Enter = arm (recording starts when you move)   q = quit",
                            {"enter": "arm", "space": "arm", "q": "quit"}) == "quit":  # fmt: skip
                    break

                # Armed: follower keeps following; recording starts on the first motion.
                background.stop()
                arm_events = {"exit_early": False}
                trigger.arm(arm_events)
                print("   armed - move when ready ...", flush=True)
                t_arm = time.perf_counter()
                record_loop(events=arm_events, dataset=None, control_time_s=float("inf"), **loop_kw)
                start_wait = time.perf_counter() - t_arm
                trigger.disarm()

                listener, events = (None, {"exit_early": False, "rerecord_episode": False, "stop_recording": False})
                if not args.fake_hardware:
                    listener, events = init_keyboard_listener()
                print(f"   {BOLD}RECORDING{RESET}  (Right = end, Left = redo, Esc = end & quit)", flush=True)
                tap.reset()
                timer = CycleTimer(hw.FPS)
                start_episode(robot)
                t0 = time.perf_counter()
                try:
                    record_loop(events=events, dataset=dataset, control_time_s=args.episode_time_s,
                                single_task=hw.RECORD_TASK, timer=timer, **loop_kw)  # fmt: skip
                finally:
                    duration = time.perf_counter() - t0
                    if listener is not None:
                        listener.stop()
                    background.start()
                Keys.flush()
                frames = dataset.writer.episode_buffer["size"] if dataset.has_pending_frames() else 0
                snap = timer.snapshot()
                loop_hz = (snap.ticks / snap.span) if snap.span else 0.0
                dups = {k: 100.0 * tap.dups[k] / max(1, tap.frames) for k in hw.CAMERA_PATHS}
                timeout = duration >= args.episode_time_s - 0.05
                print(f"   ended: {duration:.1f} s, {frames} frames ({frames / max(duration, 1e-6):.1f} fps), "
                      f"repeated frames scene {dups['scene']:.1f}% wrist {dups['wrist']:.1f}%"
                      + ("   ** TIME LIMIT REACHED **" if timeout else ""))  # fmt: skip

                if events["rerecord_episode"] or frames < hw.FPS // 2:
                    dataset.clear_episode_buffer()
                    why = "Left arrow / r pressed" if events["rerecord_episode"] else f"only {frames} frames (stray key?)"
                    print(f"   {BOLD}NOT SAVED ({why}).{RESET} Put {target} back on the mat; same pick again.")
                    continue
                print("   clutter rules: neighbour nudged -> save | two items lifted -> redo")
                choice = keys.get("s = save   r = redo this pick", {"s": "save", "r": "redo"})
                if choice == "redo":
                    dataset.clear_episode_buffer()
                    print(f"   discarded. Put {target} back on the mat; same pick again.")
                    if events["stop_recording"]:
                        break
                    continue

                print("   saving ... keep the leader still for a few seconds", flush=True)
                dataset.save_episode()
                append_sidecar(side, {
                    "episode_index": i, **schedule_fields(r), "frames": frames, "duration_s": f"{duration:.2f}",
                    "fps_effective": f"{frames / max(duration, 1e-6):.2f}", "loop_hz": f"{loop_hz:.2f}",
                    "dup_scene_pct": f"{dups['scene']:.2f}", "dup_wrist_pct": f"{dups['wrist']:.2f}",
                    "start_wait_s": f"{start_wait:.2f}", "timeout": str(timeout).lower(), "status": "ok",
                    "recorded_at": datetime.now().isoformat(timespec="seconds"),
                })  # fmt: skip
                print(f"   {BOLD}SAVED episode {i}{RESET} ({i + 1}/{len(schedule)} done).")
                i += 1
                if events["stop_recording"]:
                    break
    finally:
        background.stop()
        dataset.finalize()
        for dev in (robot, teleop):
            if dev.is_connected:
                dev.disconnect()
        if args.display and not args.fake_hardware:
            shutdown_visualization("rerun")
        done = dataset.num_episodes
        print(f"\n{BOLD}{done}/{len(schedule)} episodes in {root}. Next row: {done}.{RESET}")


def warn_if_scene_unlocked(robot) -> None:
    """Camera settings are lost after a replug/reboot. Check the ones the data depends on."""
    import shutil
    import subprocess

    if not getattr(robot, "cameras", {}):  # fake hardware
        return
    problems = []
    if shutil.which("v4l2-ctl") is None:
        problems.append("v4l2-ctl missing (sudo apt install v4l-utils)")
    else:
        for key, path in hw.CAMERA_PATHS.items():
            out = subprocess.run(["v4l2-ctl", "-d", path, "-C", "auto_exposure,exposure_dynamic_framerate"],
                                 capture_output=True, text=True).stdout  # fmt: skip
            vals = {k.strip(): v.split()[0] for k, v in (ln.split(":", 1) for ln in out.strip().splitlines() if ":" in ln)}
            if vals.get("exposure_dynamic_framerate") != "0":
                problems.append(f"{key}: dynamic frame rate is ON (camera may drop below 30 fps)")
            if key == "scene" and vals.get("auto_exposure") != "1":
                problems.append("scene: exposure is on AUTO")
    if problems:
        print(f"{BOLD}!!! Camera settings not applied: " + "; ".join(problems))
        print(f"!!! Quit (q) and run:  uv run --no-sync python vpsort/tools/camera_check.py --lock{RESET}")


def save_ref(tap: ObsTap, path: Path) -> None:
    import cv2

    frame = tap.latest.get("scene")
    if frame is None:
        print("   (no scene frame yet - reference photo skipped)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    print(f"   empty-mat photo saved: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--dataset", default=None, help="dataset folder name (default vp_b<batch>)")
    ap.add_argument("--max-episodes", type=int, default=0, help="stop after this many new episodes (0 = all)")
    ap.add_argument("--episode-time-s", type=float, default=30.0)
    ap.add_argument("--start-threshold", type=float, default=2.0, help="degrees of leader motion that start recording")
    ap.add_argument("--display", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sounds", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--streaming-encoding", action="store_true")
    # testing
    ap.add_argument("--fake-hardware", action="store_true")
    ap.add_argument("--script-keys", default=None, help="comma-separated keys replayed instead of the keyboard")
    ap.add_argument("--schedule", type=Path, default=None)
    ap.add_argument("--datasets-dir", type=Path, default=None)
    ap.add_argument("--sidecar", type=Path, default=None)
    ap.add_argument("--refs-dir", type=Path, default=None)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
