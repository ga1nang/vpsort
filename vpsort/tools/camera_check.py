"""Camera check: delivered format/fps, camera settings (--lock), and snapshots for a framing check.

  uv run --no-sync python vpsort/tools/camera_check.py            # report + snapshots
  uv run --no-sync python vpsort/tools/camera_check.py --lock     # apply the recording settings first

--lock (needs v4l-utils; run after every reboot or camera replug, and when the lighting changes):
  both cameras: power_line_frequency = 50 Hz, exposure_dynamic_framerate = 0
                (otherwise auto exposure may drop the frame rate in dark views: ~21-26 fps over the black mat)
  scene camera: auto exposure/white balance settle for 4 s, then switch to MANUAL with the 10 ms multiple
                nearest to the settled exposure, max 30 ms (no 50 Hz flicker; < 33.3 ms, so 30 fps holds),
                the settled gain, and the settled white-balance temperature
  wrist camera: stays on AUTO exposure (its view changes constantly; its manual scale is unusable:
                locking at the reported value gives a black image)
--fixed (preferred once a batch has started): apply the stored scene values from vpsort/config/scene_camera.json
  (exposure, gain; white balance only as a start value), then set the white balance so the mat's blue/red matches
  the training photos (match_white_balance), and check the mat colour per channel against the empty-mat photos of
  all batches (vpsort/labels/refs/vp_b1..3/). The Brio does not always apply a written white balance (1 Dec: same
  reported 4700 K, two different colours), so the image decides, not the reported controls. Never record or test
  on "DIFFERENT FROM THE TRAINING IMAGES": rerun, replug first if needed; if brightness is off, fix the room light.
Settings persist across LeRobot reopening the camera, until replug/reboot.
Snapshots go to vpsort/logs/camera_check/<camera>.png.
"""

from __future__ import annotations

import argparse
import functools
import glob
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hw  # noqa: E402
import segment  # noqa: E402

PROPS = {
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,  # V4L2: 1 = manual, 3 = aperture priority (auto)
    "exposure": cv2.CAP_PROP_EXPOSURE,
    "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "autofocus": cv2.CAP_PROP_AUTOFOCUS,
    "focus": cv2.CAP_PROP_FOCUS,
    "gain": cv2.CAP_PROP_GAIN,
}


def fourcc_str(v: float) -> str:
    v = int(v)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))


def read_props(cap) -> dict:
    return {k: cap.get(p) for k, p in PROPS.items()}


SCENE_EXPOSURE_MAX = 300  # units of 100 us -> 30 ms (< 33.3 ms frame time)


def v4l2_set(dev: str, **ctrls) -> None:
    args = ",".join(f"{k}={v}" for k, v in ctrls.items())
    subprocess.run(["v4l2-ctl", "-d", dev, "-c", args], check=True)


def v4l2_get(dev: str, *names: str) -> dict:
    out = subprocess.run(["v4l2-ctl", "-d", dev, "-C", ",".join(names)], check=True, capture_output=True, text=True)
    return {k.strip(): int(v.split()[0]) for k, v in (line.split(":", 1) for line in out.stdout.strip().splitlines())}


def lock(cam_key: str, path: str) -> dict:
    if shutil.which("v4l2-ctl") is None:
        raise SystemExit("v4l2-ctl not found: sudo apt install v4l-utils")
    v4l2_set(path, power_line_frequency=1, exposure_dynamic_framerate=0)
    if cam_key != "scene":  # wrist: keep auto exposure, but never let it lower the frame rate
        v4l2_set(path, auto_exposure=3)
        return v4l2_get(path, "auto_exposure", "exposure_dynamic_framerate", "power_line_frequency")
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)  # stream while auto settles (controls only adapt while streaming)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*hw.FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, hw.WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hw.HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, hw.FPS)
    v4l2_set(path, auto_exposure=3, white_balance_automatic=1)
    t = time.time()
    while time.time() - t < 4.0:
        cap.read()
    settled = v4l2_get(path, "gain", "white_balance_temperature", "exposure_time_absolute")
    # Nearest 10 ms multiple to what auto chose (no 50 Hz flicker), capped so 30 fps always holds.
    exposure = min(SCENE_EXPOSURE_MAX, max(100, round(settled["exposure_time_absolute"] / 100) * 100))
    v4l2_set(path, auto_exposure=1, exposure_time_absolute=exposure, gain=settled["gain"],
             white_balance_automatic=0)
    v4l2_set(path, white_balance_temperature=settled["white_balance_temperature"])
    cap.release()
    return {"settled_auto": settled, **v4l2_get(path, "auto_exposure", "exposure_time_absolute", "gain",
            "white_balance_automatic", "white_balance_temperature", "exposure_dynamic_framerate",
            "power_line_frequency")}


def apply_fixed(path: str) -> dict:
    import json

    vals = {k: v for k, v in json.loads((hw.PROJECT / "config" / "scene_camera.json").read_text()).items()
            if not k.startswith("_")}
    wb = vals.pop("white_balance_temperature", None)
    v4l2_set(path, power_line_frequency=1, exposure_dynamic_framerate=0, auto_exposure=1, **vals)
    v4l2_set(path, white_balance_automatic=0)  # own call: written together, the temperature was sometimes ignored
    if wb is not None:
        v4l2_set(path, white_balance_temperature=wb)
    k, br, target = match_white_balance(path)  # then match the image to the training photos (see colour_check)
    print(f"   white balance matched to the training photos: {k} K (stored start value {wb} K), "
          f"mat blue/red {br:.2f} vs {target:.2f}")
    return v4l2_get(path, "auto_exposure", "exposure_time_absolute", "gain", "white_balance_automatic",
                    "white_balance_temperature", "exposure_dynamic_framerate", "power_line_frequency")


REF_DATASETS = ("vp_b1", "vp_b2", "vp_b3")  # all training batches
COLOUR_TOL = 8.0  # % per channel vs the training photos


def mat_colour(img_bgr: np.ndarray) -> np.ndarray:
    """Median B, G, R of the mat (config/mat_region.json minus the arm); items on it barely move the median."""
    polygon = segment.load_mat_polygon()
    m = segment.mat_mask(img_bgr.shape[:2], polygon) & ~segment.arm_mask(img_bgr, segment.mat_saturation(img_bgr, polygon))
    return np.array([float(np.median(img_bgr[..., c][m])) for c in range(3)])


@functools.lru_cache(maxsize=4)
def ref_colour(datasets: tuple[str, ...] = REF_DATASETS) -> np.ndarray:
    """Median over the empty-mat photos of these batches (robust to the few blue b1 s00-s02 photos)."""
    paths = [p for d in datasets for p in sorted(glob.glob(str(hw.PROJECT / "labels" / "refs" / d / "*.png")))]
    if not paths:
        raise SystemExit(f"no empty-mat photos in vpsort/labels/refs/{{{','.join(datasets)}}}")
    return np.median([mat_colour(cv2.imread(p)) for p in paths], axis=0)


def colour_check(img_bgr: np.ndarray, datasets: tuple[str, ...] = REF_DATASETS):
    """(ok, now, ref, diff %): the scene image's mat colour vs the training photos, per channel within COLOUR_TOL.

    Judge the camera by this, not by its reported controls: on 1 Dec the same reported settings (manual, 4700 K)
    gave blue/red 0.68 once and 0.43 (= training) 6 minutes later (CAMERA_NOTES.md)."""
    now, ref = mat_colour(img_bgr), ref_colour(tuple(datasets))
    diff = 100 * (now - ref) / ref
    return bool(np.all(np.abs(diff) <= COLOUR_TOL)), now, ref, diff


def colour_text(now: np.ndarray, ref: np.ndarray, diff: np.ndarray) -> str:
    fmt = lambda v: "/".join(f"{x:.0f}" for x in v)  # noqa: E731
    return f"mat B/G/R {fmt(now)} vs training {fmt(ref)} ({'/'.join(f'{d:+.0f}' for d in diff)} %)"


def compare_with_refs(snapshot: Path, datasets: tuple[str, ...] = REF_DATASETS) -> bool:
    ok, now, ref, diff = colour_check(cv2.imread(str(snapshot)), datasets)
    print(f"   {colour_text(now, ref, diff)}: " + ("OK" if ok else
          "DIFFERENT FROM THE TRAINING IMAGES - do not record or test; rerun --fixed (replug first if it fails)"))
    return ok


WB_RANGE = (3500, 7500)  # search range for match_white_balance (K)


def _open_scene(path: str):
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*hw.FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, hw.WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, hw.HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, hw.FPS)
    return cap


def _latest(cap, n: int = 12):
    frame = None
    for _ in range(n):  # let the new setting reach the image
        ok, f = cap.read()
        frame = f if ok else frame
    if frame is None:
        raise SystemExit("scene camera delivered no image (replug, then rerun)")
    return frame


def match_white_balance(path: str, steps: int = 8) -> tuple[int, float, float]:
    """Set the scene white balance so the mat's blue/red matches the training photos. Returns (K, b/r, target b/r).

    Written temperatures do take effect when written in their own call with auto WB off (sweep, 1 Dec: 4700 K ->
    0.70, 5600 K -> 0.44, monotonic); what the camera sometimes ignores is the value written together with turning
    auto off. Higher K = warmer (lower blue/red). One open stream for the whole search: repeated open/close
    preceded a USB disconnect on 1 Dec."""
    ref = ref_colour()
    target = ref[0] / ref[2]
    lo, hi = WB_RANGE
    v4l2_set(path, white_balance_automatic=0)
    cap = _open_scene(path)
    try:
        for _ in range(steps):  # bisection, ~16 K resolution
            mid = (lo + hi) // 2
            v4l2_set(path, white_balance_temperature=mid)
            b, _, r = mat_colour(_latest(cap))
            lo, hi = (mid, hi) if b / r > target else (lo, mid)
        best = (lo + hi) // 2
        v4l2_set(path, white_balance_temperature=best)
        b, _, r = mat_colour(_latest(cap, 20))
    finally:
        cap.release()
    return best, b / r, target


def measure(cam_key: str, seconds: float, out_dir: Path) -> dict:
    """Open through LeRobot exactly like recording does; measure distinct frames per second."""
    from lerobot.cameras.opencv import OpenCVCamera

    cam = OpenCVCamera(hw.camera_configs()[cam_key])
    cam.connect()
    vc = cam.videocapture
    info = {
        "fourcc": fourcc_str(vc.get(cv2.CAP_PROP_FOURCC)),
        "size": (int(vc.get(cv2.CAP_PROP_FRAME_WIDTH)), int(vc.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps_setting": vc.get(cv2.CAP_PROP_FPS),
        "props_after_reopen": read_props(vc),
    }
    seen, prev, distinct, t0 = 0, None, 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:  # poll at ~100 Hz, count new frames
        f = cam.read_latest()
        h = zlib.crc32(f[::8, ::8].tobytes())
        if h != prev:
            distinct += 1
            prev = h
        seen += 1
        time.sleep(0.01)
    info["distinct_fps"] = distinct / seconds
    frame = cam.read_latest()
    cam.disconnect()
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{cam_key}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    info["snapshot"] = str(out_dir / f"{cam_key}.png")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", action="store_true", help="apply the recording camera settings (see above)")
    ap.add_argument("--fixed", action="store_true", help="apply vpsort/config/scene_camera.json (see above)")
    ap.add_argument("--dataset", nargs="+", default=list(REF_DATASETS),
                    help="batches whose empty-mat photos the colour check compares against (default: all)")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--out", type=Path, default=hw.PROJECT / "logs" / "camera_check")
    args = ap.parse_args()

    for key, path in hw.CAMERA_PATHS.items():
        print(f"== {key}: {path}")
        if not Path(path).exists():
            print("   NOT CONNECTED")
            continue
        if args.fixed:
            print("   settings:", apply_fixed(path) if key == "scene" else lock(key, path))
        elif args.lock:
            print("   settings:", lock(key, path))
        info = measure(key, args.seconds, args.out)
        print(f"   format {info['fourcc']} {info['size'][0]}x{info['size'][1]} @ {info['fps_setting']:.0f} fps setting; "
              f"measured {info['distinct_fps']:.1f} distinct frames/s")
        print("   after LeRobot reopen:", {k: round(v, 1) for k, v in info["props_after_reopen"].items()})
        print("   snapshot:", info["snapshot"])
        if key == "scene":
            compare_with_refs(Path(info["snapshot"]), tuple(args.dataset))


if __name__ == "__main__":
    main()
