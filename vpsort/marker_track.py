"""Keep the visual-prompt marker on the target while it is on the mat, and judge progress (run time only).

Training drew the marker once at the target's first-frame position and held it fixed; that matches the item only
while the item does not move. Light items get pushed by the gripper before the grasp, leaving the marker on empty
mat (see PROGRESS.md, open issues). This module:

  MarkerTracker   follows the target's image patch (template matching around the marker, every `every` frames)
                  and moves the marker with it, until the grasp starts (gripper opened, then closing) or while the
                  arm covers the patch (then it holds). Only small, confident moves are accepted.
  ProgressMonitor watches the joint state: once the arm has left the start pose and is back there for `hold_s`,
                  the attempt is over: "no_progress" if the target is still visible at the marker, "returned" if not.
  locate()        finds the target again in a post-attempt snapshot (re-mark for the next attempt).

All images are RGB uint8, 640x480, as the robot returns them. Pure functions/classes, unit-tested in
tests/test_marker_track.py; tools/test_policy.py wires them into lerobot-rollout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

import segment

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER = "gripper"


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)


def crop(img: np.ndarray, cx: float, cy: float, half: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Patch of half-size `half` around (cx, cy), clipped to the image; returns (patch, (x0, y0))."""
    h, w = img.shape[:2]
    x0, y0 = max(0, int(round(cx)) - half), max(0, int(round(cy)) - half)
    x1, y1 = min(w, int(round(cx)) + half + 1), min(h, int(round(cy)) + half + 1)
    return img[y0:y1, x0:x1], (x0, y0)


def match(gray: np.ndarray, template: np.ndarray, t_off: tuple[float, float], cx: float, cy: float,
          radius: int) -> tuple[float, float, float]:
    """Best match of `template` with its centre within `radius` px of (cx, cy).

    t_off = position of the marker point inside the template. Returns (x, y, score), score in [-1, 1]."""
    th, tw = template.shape[:2]
    win, (wx, wy) = crop(gray, cx, cy, radius + max(th, tw))
    if win.shape[0] < th or win.shape[1] < tw:
        return cx, cy, -1.0
    res = cv2.matchTemplate(win, template, cv2.TM_CCOEFF_NORMED)
    # only centres within `radius` of (cx, cy)
    ys, xs = np.mgrid[0 : res.shape[0], 0 : res.shape[1]]
    px, py = wx + xs + t_off[0], wy + ys + t_off[1]
    res = np.where((px - cx) ** 2 + (py - cy) ** 2 <= radius**2, res, -1.0)
    iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
    return float(px[iy, ix]), float(py[iy, ix]), float(res[iy, ix])


@dataclass
class TrackerConfig:
    half: int = 24  # template half-size (px); the marker ring radius is 28, small items are ~40-80 px
    item_half: int = 60  # window for the clicked item's own pixels (presence check); items are ~40-110 px
    item_snap: int = 15  # px; a click this close to the item's edge still selects it
    item_diff: float = 22.0  # colour distance from the mat (segment.DIFF_THRESHOLD) for "item pixel"...
    item_diff_low: float = 12.0  # ...or this, if that finds < min_item_area px: low-contrast items (metal cap,
    min_item_area: int = 150  # nail clippers, brown folded carton) give 0-150 px at 22 on recorded episodes
    present_frac: float = 0.5  # presence() at or above this = the target still lies there
    reopen_frac: float = 0.75  # stricter presence for the un-freeze (arm still near the spot): on recorded episodes
    # the false un-freezes after the release had 0.51-0.69; unsure = stay frozen (the old behaviour)
    same_colour: float = 20.0  # Lab distance (lightness half-weighted) to the item's first-snapshot colour, per px
    item_radius: int = 45  # px around the click: the item mask is cut to this disk (bags merged with neighbours)
    min_presence_area: int = 60  # fewer item pixels than this: the colour check is unreliable, use the template...
    fallback_score: float = 0.93  # ...with this strict score (recorded: placed metal caps 0.83-0.87, present 0.99)
    every: int = 3  # frames between updates (10 Hz at 30 fps)
    radius: int = 30  # max move per update (px)
    min_score: float = 0.6  # TM_CCOEFF_NORMED to call the target visible (progress check, post-attempt search)
    move_score: float = 0.75  # stricter score needed to MOVE the marker: on recorded episodes, 0.6-0.65 matches
    # happened only while the gripper touched the item (half-hidden), never for a real push
    min_move: float = 3.0  # px; smaller shifts are noise
    max_arm_overlap: float = 0.15  # hold while the arm covers more of the patch than this
    grip_open: float = 8.0  # gripper.pos above this = opened for a grasp (rest/closed ~1.4, open ~27)
    grip_close_drop: float = 3.0  # ...then this much below its peak = closing on the item -> freeze. An absolute
    # drop, because thick items (plastic cap, sponge) stop the gripper at ~20 of a ~30 peak; a fraction of the peak
    # never triggered there and the marker followed the lifted item
    grip_reopen: float = 5.0  # frozen, then the gripper opens this much above its lowest value = grasp released or
    # missed. If the target still lies at the marker, the close was not a grasp (closed in the air / missed it;
    # jittery SmolVLA/ACT grippers do this, 13 of 14 frozen robot attempts on 1 Dec left the item on the mat):
    # un-freeze and track again. If it is gone, it left in the gripper: stay frozen for good, as in training.
    # (Rejected alternative: freeze only while the arm covers the marker. On 24 recorded episodes the arm mask covers
    # a median 0 % of the patch at the real grasp, oblique camera, so that rule would almost never freeze.)
    reopen_score: float = 0.8  # match needed to call the target "still there" at that decision. Stricter than
    # min_score: on recorded episodes the empty mat where the item had been scores 0.61-0.74 after the release;
    # an item left on the mat scored 0.80-0.999 in the robot attempts. Unsure = stay frozen (the old behaviour)


class MarkerTracker:
    def __init__(self, first_rgb: np.ndarray, point: tuple[float, float], cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.point = (float(point[0]), float(point[1]))
        gray = _gray(first_rgb)
        self.template, (x0, y0) = crop(gray, *self.point, self.cfg.half)
        self.t_off = (self.point[0] - x0, self.point[1] - y0)
        bgr = cv2.cvtColor(first_rgb, cv2.COLOR_RGB2BGR)
        polygon = self.mat_polygon = segment.load_mat_polygon()
        self.mat_sat = segment.mat_saturation(bgr, polygon)
        self._init_item_mask(bgr, polygon)
        self.frame = 0
        self.frozen = False
        self.final = False  # frozen for good: the target left with the gripper
        self.freezes = 0  # how often the grasp rule froze the marker
        self.unfreezes = 0  # ...and how often a close turned out not to be a grasp
        self.grip_peak = 0.0
        self.grip_trough = 0.0
        self.reopened = False  # frozen and the gripper re-opened: decide (target still there?) on the next free view
        self.visible = True
        self.last_score = 1.0
        self.moves: list[tuple[int, float, float, float]] = []  # (frame, x, y, score) of every accepted move

    def _init_item_mask(self, bgr: np.ndarray, polygon: np.ndarray) -> None:
        """The clicked item's own pixels (not mat-coloured, connected to the click), as offsets from the point."""
        c = self.cfg
        lab = segment._lab(bgr)
        on_mat = segment.mat_mask(bgr.shape[:2], polygon) & ~segment.arm_mask(bgr, self.mat_sat)
        self.mat_lab = np.median(lab[on_mat], axis=0) if on_mat.any() else np.median(lab.reshape(-1, 3), axis=0)
        win, (x0, y0) = crop(lab, *self.point, c.item_half)
        dist = segment._dist(win.copy(), self.mat_lab)
        px, py = int(round(self.point[0])) - x0, int(round(self.point[1])) - y0
        yy, xx = np.mgrid[0 : dist.shape[0], 0 : dist.shape[1]]
        disk = np.hypot(xx - px, yy - py) <= c.item_radius  # keeps neighbouring items/shadows out of the mask
        for thr in (c.item_diff, c.item_diff_low):
            fg = cv2.morphologyEx((dist > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) & disk
            _, comp = cv2.connectedComponents(fg)
            ys, xs = np.nonzero(fg)
            keep = np.zeros_like(fg, bool)
            if len(xs):  # the component under the click, else the nearest one within item_snap px
                d = np.hypot(xs - px, ys - py)
                if d.min() <= c.item_snap:
                    keep = comp == comp[ys[d.argmin()], xs[d.argmin()]]
            self.item_thr = thr
            if keep.sum() >= c.min_item_area:
                break
        ys, xs = np.nonzero(keep)
        self.item_offsets = (ys + y0 - self.point[1], xs + x0 - self.point[0])  # float offsets from the point
        self.item_area = len(xs)
        self.item_lab = win[ys, xs]  # the item's own colours, per pixel

    def presence(self, rgb: np.ndarray, x: float, y: float) -> float:
        """Fraction of the clicked item's pixels, placed at (x, y), that still differ from the mat colour AND still
        have the item's own colour (from the first snapshot).

        ~1 = the item lies there, ~0 = empty mat or something else on the spot. The own-colour test matters: the
        white arm over the spot is not mat-coloured either, and segment.arm_mask misses parts of the arm (recorded
        episodes: 28 of 120 false un-freezes without it). Unlike the template score it does not rate empty mat as
        the item (placed items scored up to 0.95 with locate())."""
        if self.item_area == 0:
            return float("nan")  # no item pixels found at the click: can't tell
        h, w = rgb.shape[:2]
        ys = np.round(self.item_offsets[0] + y).astype(int)
        xs = np.round(self.item_offsets[1] + x).astype(int)
        ok = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        if not ok.any():
            return 0.0
        lab = segment._lab(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[ys[ok], xs[ok]]
        not_mat = segment._dist(lab.copy(), self.mat_lab) > self.item_thr
        same = segment._dist(lab.copy(), self.item_lab[ok]) < self.cfg.same_colour
        return float((not_mat & same).sum() / self.item_area)

    def target_present(self, rgb: np.ndarray, radius: int = 80) -> tuple[float, float, bool, float]:
        """Is the target still on the mat (arm out of the way)? Returns (x, y, present, presence).

        Where: locate()'s match if it is strong (the item was pushed), else the tracked point (a weak match within
        `radius` is usually the bin edge, the mat edge or another item, not the target). Whether: the colour check
        presence(). Only matches on the mat count; the default radius is 80, not locate()'s 120: on recorded episodes
        every wrong strong match was 94-120 px away (back edge, bin). Recorded episodes, every 2nd of 360: the old
        rule (locate score >= 0.6) called 106 of 180 placed items present."""
        x, y, score = locate(rgb, self, radius)
        if score < self.cfg.reopen_score or cv2.pointPolygonTest(self.mat_polygon, (float(x), float(y)), False) < 0:
            x, y = self.point
        f = self.presence(rgb, x, y)
        if self.item_area < self.cfg.min_presence_area:  # too few item pixels: strict template match at the point
            *_, s = match(_gray(rgb), self.template, self.t_off, *self.point, self.cfg.radius)
            return x, y, s >= self.cfg.fallback_score, f
        return x, y, f >= self.cfg.present_frac, f

    def arm_overlap(self, rgb: np.ndarray, x: float, y: float) -> float:
        arm = segment.arm_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.mat_sat)
        patch, _ = crop(arm.astype(np.uint8), x, y, self.cfg.half)
        return float(patch.mean()) if patch.size else 1.0

    def update(self, rgb: np.ndarray, gripper: float | None = None) -> tuple[float, float]:
        """Call once per frame with the raw (unmarked) scene image; returns the marker point to draw."""
        c = self.cfg
        self.frame += 1
        if gripper is not None and not self.frozen:
            self.grip_peak = max(self.grip_peak, gripper)
            if self.grip_peak > c.grip_open and gripper < self.grip_peak - c.grip_close_drop:
                self.frozen = True  # grasp started: the marker stays, as in training (unless it was no grasp)
                self.freezes += 1
                self.grip_trough = gripper
        elif gripper is not None and self.frozen and not self.final:
            self.grip_trough = min(self.grip_trough, gripper)
            self.reopened = self.reopened or gripper > self.grip_trough + c.grip_reopen
        if self.frozen and self.reopened and not self.final and self.frame % c.every == 0 \
                and self.arm_overlap(rgb, *self.point) <= c.max_arm_overlap:  # fmt: skip
            *_, present, frac = self.target_present(rgb, radius=c.radius)
            self.visible = present
            if present and (frac != frac or frac >= c.reopen_frac):  # still on the mat: no grasp, track again
                self.frozen, self.reopened = False, False
                self.grip_peak = gripper if gripper is not None else 0.0
                self.unfreezes += 1
            else:  # target gone: it left in the gripper
                self.final = True
        if self.frozen or self.frame % c.every:
            return self.point
        if self.arm_overlap(rgb, *self.point) > c.max_arm_overlap:
            return self.point  # occluded: hold, never follow the arm
        x, y, score = match(_gray(rgb), self.template, self.t_off, *self.point, c.radius)
        self.last_score = score
        self.visible = score >= c.min_score
        if score >= c.move_score and np.hypot(x - self.point[0], y - self.point[1]) >= c.min_move \
                and self.arm_overlap(rgb, x, y) <= c.max_arm_overlap:  # fmt: skip
            self.point = (x, y)
            self.moves.append((self.frame, x, y, score))
        return self.point


def locate(rgb: np.ndarray, tracker: MarkerTracker, radius: int = 120) -> tuple[float, float, float]:
    """Search the target in a post-attempt snapshot (arm back home) near its last marker point."""
    return match(_gray(rgb), tracker.template, tracker.t_off, *tracker.point, radius)


@dataclass
class ProgressMonitor:
    away_deg: float = 40.0  # the arm "left" once the joints are this far from the start pose (L2, degrees)
    home_deg: float = 15.0  # ...and is "back" within this distance (episode ends are ~2-18 deg from the start)
    hold_s: float = 1.0  # back home for this long = the attempt is over
    fps: float = 30.0
    start: np.ndarray | None = None
    left: bool = False
    home_frames: int = 0
    max_dist: float = 0.0
    history: list[float] = field(default_factory=list)

    def update(self, obs: dict) -> bool:
        """Feed every observation; True once the arm has gone out and come back home (attempt finished)."""
        q = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=float)
        if self.start is None:
            self.start = q
        d = float(np.linalg.norm(q - self.start))
        self.max_dist = max(self.max_dist, d)
        self.left = self.left or d > self.away_deg
        self.home_frames = self.home_frames + 1 if (self.left and d < self.home_deg) else 0
        return self.home_frames >= self.hold_s * self.fps
