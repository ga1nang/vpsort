"""Fake robot and teleop for hardware-free tests of the recording tools.

Built on LeRobot's own test mocks (tests/mocks/), extended with the two cameras and the six
SO-101 joints so the dataset features match the real setup.
"""

from __future__ import annotations

import sys
from functools import cached_property

import numpy as np

from hw import CAMERA_PATHS, HEIGHT, REPO, WIDTH

sys.path.insert(0, str(REPO))
from tests.mocks.mock_robot import MockRobot, MockRobotConfig  # noqa: E402
from tests.mocks.mock_teleop import MockTeleop, MockTeleopConfig  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class FakeRobot(MockRobot):
    """Six joints plus `scene` and `wrist` cameras that return fresh noise frames."""

    name = "so_follower"

    def __init__(self, repeat_every: int = 0) -> None:
        super().__init__(MockRobotConfig(n_motors=len(JOINTS)))
        self.motors = JOINTS
        self._rng = np.random.default_rng(0)
        self._repeat_every = repeat_every  # >0: every n-th frame repeats the previous one (dup-frame test)
        self._calls = 0
        self._last: dict[str, np.ndarray] = {}

    @cached_property
    def observation_features(self) -> dict:
        return {**{f"{j}.pos": float for j in JOINTS}, **{c: (HEIGHT, WIDTH, 3) for c in CAMERA_PATHS}}

    @cached_property
    def action_features(self) -> dict:
        return {f"{j}.pos": float for j in JOINTS}

    def get_observation(self) -> dict:
        self._calls += 1
        obs = {f"{j}.pos": float(self._rng.uniform(-90, 90)) for j in JOINTS}
        for cam in CAMERA_PATHS:
            if self._repeat_every and self._calls % self._repeat_every == 0 and cam in self._last:
                obs[cam] = self._last[cam]
            else:
                obs[cam] = self._rng.integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
            self._last[cam] = obs[cam]
        return obs


class FakeTeleop(MockTeleop):
    """Six joints with random positions, so the motion trigger fires on the first tick."""

    def __init__(self) -> None:
        super().__init__(MockTeleopConfig(n_motors=len(JOINTS)))
        self.motors = JOINTS

    @cached_property
    def action_features(self) -> dict:
        return {f"{j}.pos": float for j in JOINTS}
