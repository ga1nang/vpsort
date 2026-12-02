"""Single source of hardware settings for recording, camera checks and run time.

Everything that touches the robot or cameras imports from here, so training data and
run-time inference always use the same ports, camera keys, resolution and calibration.
Stable /dev/*/by-id paths are used because /dev/ttyACM* and /dev/video* numbers change.
"""

from __future__ import annotations

from pathlib import Path

PROJECT = Path(__file__).resolve().parent  # vpsort/
REPO = PROJECT.parent  # lerobot checkout
DATASETS = REPO / "datasets"  # all data stays here; nothing is uploaded to the Hugging Face Hub
LOCAL_NAMESPACE = "local"  # repo_id prefix (local/vp_b1); anonymous, no username needed

FOLLOWER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90101744-if00"
LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79083370-if00"
FOLLOWER_ID = "so101_follower_std"  # calibration file names; never recalibrate before the deadline
LEADER_ID = "so101_leader_std"

FPS = 30
WIDTH, HEIGHT = 640, 480
CAMERA_PATHS = {
    "scene": "/dev/v4l/by-id/usb-046d_Brio_100_2629APTR3DJ8-video-index0",  # Logitech Brio 100, fixed
    "wrist": "/dev/v4l/by-id/usb-Generic_USB_HD_Camera_200910120001-video-index0",  # on the gripper
}
FOURCC = "MJPG"

# Fixed bin layout (both boxes stand left of the robot, seen from the scene camera). Never move them.
BIN_LOCATION = {"white": "NEAR box (front-left)", "black": "FAR box (back-left)"}

RECORD_TASK = "Pick the marked item and place it in the bin"  # generic; real labels live in the sidecar
VIDEO_CODEC = "h264"
VIDEO_CRF = 23


def camera_configs() -> dict:
    from lerobot.cameras.opencv import OpenCVCameraConfig

    return {
        key: OpenCVCameraConfig(index_or_path=Path(path), width=WIDTH, height=HEIGHT, fps=FPS, fourcc=FOURCC)
        for key, path in CAMERA_PATHS.items()
    }


def robot_config():
    from lerobot.robots.so_follower import SO101FollowerConfig

    return SO101FollowerConfig(port=FOLLOWER_PORT, id=FOLLOWER_ID, cameras=camera_configs())


def teleop_config():
    from lerobot.teleoperators.so_leader import SO101LeaderConfig

    return SO101LeaderConfig(port=LEADER_PORT, id=LEADER_ID)


def rgb_encoder():
    from lerobot.configs.video import RGBEncoderConfig

    return RGBEncoderConfig(vcodec=VIDEO_CODEC, crf=VIDEO_CRF)


def read_items(path: Path | None = None) -> list[dict]:
    import csv

    with open(path or PROJECT / "items_seen.csv", newline="") as f:
        return list(csv.DictReader(f))
