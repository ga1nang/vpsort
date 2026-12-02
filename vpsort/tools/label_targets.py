"""Label the target item's position (first scene frame) for every episode of a batch.

  uv run --no-sync python vpsort/tools/label_targets.py --batch 1               # review all episodes
  uv run --no-sync python vpsort/tools/label_targets.py --batch 1 --only-flagged
  uv run --no-sync python vpsort/tools/label_targets.py --batch 1 --episodes 5,17   # reopen these to fix them
  uv run --no-sync python vpsort/tools/label_targets.py --batch 1 --auto-only   # no window: suggestions + report

Steps (the first two run once per batch and are cached):
  1. Extract the first and last scene frame of every episode -> vpsort/labels/frames/<dataset>/ep###_{first,last}.png
  2. Auto-suggest the target with segment.detect_target (empty-mat photo + first/last frame).
     Flags: none (nothing vanished), ambiguous (2+ vanished regions), edge (at the mat border).
  3. Review window: the suggestion is shown as the marker ring; Enter accepts it, a click moves it.

Keys in the window
  Enter / space   accept the point shown and go to the next episode
  left click      put the point here (then Enter); the item region under the click gives the box
  Tab             show the LAST frame instead (to see which item disappeared); Tab again = back
  <- / ->         previous / next episode without changing anything
  BackSpace       clear this episode's label
  k               skip: target not visible (stored as source=skip)
  q / Esc         save and quit (labels are saved after every accept; rerun continues)

Output: vpsort/labels/b<N>_targets.csv, one row per episode:
  episode_index, scene_id, pick_order, target_item, bin, target_cx, target_cy, bbox_x, bbox_y, bbox_w, bbox_h,
  auto_cx, auto_cy, auto_flag, source (auto | click | skip), labelled_at
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hw  # noqa: E402
import segment  # noqa: E402
from make_schedule import read_schedule  # noqa: E402
from markers import draw_marker  # noqa: E402  (the same drawing as in training and at run time)

COLUMNS = ["episode_index", "scene_id", "pick_order", "target_item", "bin", "target_cx", "target_cy",
           "bbox_x", "bbox_y", "bbox_w", "bbox_h", "auto_cx", "auto_cy", "auto_flag", "source", "labelled_at"]  # fmt: skip
SCENE_KEY = "observation.images.scene"


def frame_paths(frames_dir: Path, ep: int) -> tuple[Path, Path]:
    return frames_dir / f"ep{ep:03d}_first.png", frames_dir / f"ep{ep:03d}_last.png"


def extract_frames(dataset_root: Path, frames_dir: Path) -> int:
    """Write each episode's first and last scene frame as PNG (skips files that exist). Returns the episode count."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset(f"{hw.LOCAL_NAMESPACE}/{dataset_root.name}", root=dataset_root)
    eps = ds.meta.episodes
    frames_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in range(ds.num_episodes) if not all(p.exists() for p in frame_paths(frames_dir, i))]
    for k, i in enumerate(todo):
        a, b = int(eps["dataset_from_index"][i]), int(eps["dataset_to_index"][i]) - 1
        for idx, path in zip((a, b), frame_paths(frames_dir, i), strict=True):
            img = (ds[idx][SCENE_KEY].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"\r   extracting frames {k + 1}/{len(todo)}", end="", flush=True)
    if todo:
        print()
    return ds.num_episodes


def blob_at(mask: np.ndarray, x: int, y: int) -> tuple[int, int, int, int] | None:
    """Bounding box of the vanished region under (x, y), if any."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    i = lab[y, x]
    return tuple(int(v) for v in stats[i, :4]) if i > 0 else None


def read_labels(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {int(r["episode_index"]): r for r in csv.DictReader(f)}


def write_labels(path: Path, labels: dict[int, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for ep in sorted(labels):
            w.writerow({k: labels[ep].get(k, "") for k in COLUMNS})
    tmp.replace(path)  # never leave a half-written file


def auto_suggest(schedule: list[dict], frames_dir: Path, refs_dir: Path, n_eps: int) -> dict[int, dict]:
    polygon = segment.load_mat_polygon()
    out = {}
    for row in schedule[:n_eps]:
        ep = row["episode_idx"]
        fp, lp = frame_paths(frames_dir, ep)
        first, last = cv2.imread(str(fp)), cv2.imread(str(lp))
        ref = cv2.imread(str(refs_dir / f"{row['scene_id']}.png"))
        if ref is None:
            raise SystemExit(f"missing empty-mat photo {refs_dir / (row['scene_id'] + '.png')}")
        det = segment.detect_target(first, last, ref, polygon)
        b = det.best
        out[ep] = {
            "auto_cx": b.cx if b else "", "auto_cy": b.cy if b else "", "auto_flag": det.flag,
            "bbox": b.bbox if b else None,
            "mask": segment.vanished_mask(first, last, ref, segment.search_region(first, last, ref, polygon)),
        }  # fmt: skip
    return out


def base_row(row: dict) -> dict:
    return {"episode_index": row["episode_idx"], "scene_id": row["scene_id"], "pick_order": row["pick_order"],
            "target_item": row["target_item"], "bin": row["bin"]}  # fmt: skip


def report(labels: dict[int, dict], auto: dict[int, dict], n_eps: int) -> str:
    flags: dict[str, int] = {}
    for a in auto.values():
        flags[a["auto_flag"]] = flags.get(a["auto_flag"], 0) + 1
    lines = [f"auto suggestions: {n_eps} episodes, flags {flags}"]
    done = [r for r in labels.values() if r.get("source")]
    if done:
        src: dict[str, int] = {}
        for r in done:
            src[r["source"]] = src.get(r["source"], 0) + 1
        lines.append(f"labelled {len(done)}/{n_eps}: {src}")
        # accuracy of the auto suggestion against the reviewed label (a click within 20 px counts as correct)
        rev = [r for r in done if r["source"] in ("auto", "click") and r["auto_cx"] != ""]
        if rev:
            err = [np.hypot(float(r["target_cx"]) - float(r["auto_cx"]), float(r["target_cy"]) - float(r["auto_cy"]))
                   for r in rev]  # fmt: skip
            ok = sum(e <= 20 for e in err)
            lines.append(f"auto suggestion within 20 px of the reviewed point: {ok}/{len(rev)} ({100 * ok / len(rev):.0f} %)")
    return "\n".join(lines)


# ---------------------------------------------------------------- review window


class Reviewer:
    ZOOM = 3  # magnifier factor
    MAG = 240  # magnifier size in px

    def __init__(self, schedule, auto, labels, frames_dir, out_path, order, scale):
        import tkinter as tk

        from PIL import Image, ImageTk

        self.tk, self.Image, self.ImageTk = tk, Image, ImageTk
        self.schedule = {r["episode_idx"]: r for r in schedule}
        self.auto, self.labels, self.frames_dir, self.out_path = auto, labels, frames_dir, out_path
        self.order, self.pos, self.scale = order, 0, scale
        self.show_last, self.point, self.cur = False, None, None

        self.root = tk.Tk()
        self.root.title("label targets")
        w, h = int(hw.WIDTH * scale), int(hw.HEIGHT * scale)
        self.header = tk.Label(self.root, font=("Helvetica", 16, "bold"), anchor="w", justify="left")
        self.header.grid(row=0, column=0, columnspan=2, sticky="we", padx=8, pady=4)
        self.canvas = tk.Canvas(self.root, width=w, height=h, highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=1, column=0, rowspan=2)
        self.thumb = tk.Canvas(self.root, width=self.MAG, height=int(self.MAG * hw.HEIGHT / hw.WIDTH))
        self.thumb.grid(row=1, column=1, sticky="n", padx=6)
        self.mag = tk.Canvas(self.root, width=self.MAG, height=self.MAG)
        self.mag.grid(row=2, column=1, sticky="n", padx=6)
        self.footer = tk.Label(self.root, anchor="w", justify="left", font=("Helvetica", 11),
                               text="Enter accept   click move point   Tab first/last frame   <- -> navigate   "
                                    "BackSpace clear   k skip (not visible)   q quit")  # fmt: skip
        self.footer.grid(row=3, column=0, columnspan=2, sticky="we", padx=8, pady=4)

        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Motion>", self.on_motion)
        for key, fn in [("<Return>", self.accept), ("<space>", self.accept), ("<Tab>", self.toggle),
                        ("<Left>", lambda e: self.go(-1)), ("<Right>", lambda e: self.go(1)),
                        ("<BackSpace>", self.clear), ("k", self.skip), ("q", self.quit), ("<Escape>", self.quit)]:  # fmt: skip
            self.root.bind(key, fn)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.load()

    # -- state
    def ep(self) -> int:
        return self.order[self.pos]

    def load(self) -> None:
        ep = self.ep()
        fp, lp = frame_paths(self.frames_dir, ep)
        self.first = cv2.cvtColor(cv2.imread(str(fp)), cv2.COLOR_BGR2RGB)
        self.last = cv2.cvtColor(cv2.imread(str(lp)), cv2.COLOR_BGR2RGB)
        lab, a = self.labels.get(ep, {}), self.auto[ep]
        if lab.get("source") in ("auto", "click"):
            self.point = (int(float(lab["target_cx"])), int(float(lab["target_cy"])))
        elif lab.get("source") == "skip":
            self.point = None
        else:
            self.point = (int(a["auto_cx"]), int(a["auto_cy"])) if a["auto_cx"] != "" else None
        self.clicked = lab.get("source") == "click"
        self.show_last = False
        self.redraw()

    def redraw(self) -> None:
        ep, row, a = self.ep(), self.schedule[self.ep()], self.auto[self.ep()]
        lab = self.labels.get(ep, {})
        status = lab.get("source") or "not labelled"
        flag = a["auto_flag"]
        done = sum(1 for r in self.labels.values() if r.get("source"))
        self.header.config(
            text=f"ep {ep}  ({self.pos + 1}/{len(self.order)} in this pass, {done} labelled)   {row['scene_id']} pick "
                 f"{row['pick_order']}/6\nTARGET: {row['target_item'].upper().replace('_', ' ')}  -> {row['bin']} bin"
                 f"      auto: {flag}{'  <-- CHECK' if flag != 'ok' else ''}      label: {status}"
                 + ("      [LAST FRAME]" if self.show_last else ""),
            fg="#b00000" if flag != "ok" else "#000000")  # fmt: skip
        img = (self.last if self.show_last else self.first).copy()
        if self.point:
            img = draw_marker(img, *self.point)
        self.photo = self._to_photo(img, self.scale)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        other = self.first if self.show_last else self.last
        self.thumb_photo = self._to_photo(other, self.MAG / hw.WIDTH)
        self.thumb.delete("all")
        self.thumb.create_image(0, 0, anchor="nw", image=self.thumb_photo)
        self.thumb.create_text(4, 4, anchor="nw", fill="yellow", font=("Helvetica", 10, "bold"),
                               text="first frame" if self.show_last else "last frame")  # fmt: skip

    def _to_photo(self, rgb: np.ndarray, scale: float):
        h, w = rgb.shape[:2]
        im = self.Image.fromarray(rgb).resize((int(w * scale), int(h * scale)), self.Image.BILINEAR)
        return self.ImageTk.PhotoImage(im)

    # -- events
    def to_img(self, e) -> tuple[int, int]:
        return (min(hw.WIDTH - 1, max(0, int(e.x / self.scale))), min(hw.HEIGHT - 1, max(0, int(e.y / self.scale))))

    def on_motion(self, e) -> None:
        x, y = self.to_img(e)
        r = self.MAG // (2 * self.ZOOM)
        src = self.last if self.show_last else self.first
        crop = np.zeros((2 * r, 2 * r, 3), np.uint8)
        y0, x0 = y - r, x - r
        ys, xs = slice(max(0, y0), min(hw.HEIGHT, y + r)), slice(max(0, x0), min(hw.WIDTH, x + r))
        crop[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = src[ys, xs]
        self.mag_photo = self._to_photo(crop, self.ZOOM)
        self.mag.delete("all")
        self.mag.create_image(0, 0, anchor="nw", image=self.mag_photo)
        c = self.MAG // 2
        self.mag.create_line(c - 10, c, c + 10, c, fill="magenta")
        self.mag.create_line(c, c - 10, c, c + 10, fill="magenta")

    def on_click(self, e) -> None:
        self.point, self.clicked = self.to_img(e), True
        self.redraw()

    def toggle(self, e=None):
        self.show_last = not self.show_last
        self.redraw()
        return "break"  # keep Tab from moving the keyboard focus

    def go(self, step: int) -> None:
        self.pos = min(len(self.order) - 1, max(0, self.pos + step))
        self.load()

    def _store(self, source: str) -> None:
        ep, a = self.ep(), self.auto[self.ep()]
        row = {**base_row(self.schedule[ep]), "auto_cx": a["auto_cx"], "auto_cy": a["auto_cy"],
               "auto_flag": a["auto_flag"], "source": source, "labelled_at": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
        if source != "skip":
            x, y = self.point
            box = a["bbox"] if source == "auto" else blob_at(a["mask"], x, y)
            row.update(target_cx=x, target_cy=y)
            if box:
                row.update(bbox_x=box[0], bbox_y=box[1], bbox_w=box[2], bbox_h=box[3])
        self.labels[ep] = row
        write_labels(self.out_path, self.labels)

    def accept(self, e=None) -> None:
        if self.point is None:
            self.header.config(text=self.header.cget("text") + "\nNo point: click the target, or press k to skip")
            return
        self._store("click" if self.clicked else "auto")
        self.next_or_finish()

    def skip(self, e=None) -> None:
        self._store("skip")
        self.next_or_finish()

    def clear(self, e=None) -> None:
        self.labels.pop(self.ep(), None)
        write_labels(self.out_path, self.labels)
        self.load()

    def next_or_finish(self) -> None:
        if self.pos == len(self.order) - 1:
            self.quit()
        else:
            self.go(1)

    def quit(self, e=None) -> None:
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--dataset", default=None, help="dataset name (default vp_b<N>)")
    ap.add_argument("--datasets-dir", type=Path, default=hw.DATASETS)
    ap.add_argument("--only-flagged", action="store_true", help="review only episodes the auto step flagged")
    ap.add_argument("--all", action="store_true", help="also show episodes that are already labelled")
    ap.add_argument("--episodes", default=None,
                    help="comma-separated episode numbers to (re)open, labelled or not, e.g. 5,17,42")  # fmt: skip
    ap.add_argument("--auto-only", action="store_true", help="no window: extract, suggest, print the report")
    ap.add_argument("--scale", type=float, default=1.5, help="window size factor for the 640x480 frame")
    ap.add_argument("--out", type=Path, default=None, help="default vpsort/labels/b<N>_targets.csv")
    args = ap.parse_args()

    name = args.dataset or f"vp_b{args.batch}"
    root = args.datasets_dir / name
    frames_dir = hw.PROJECT / "labels" / "frames" / name
    refs_dir = hw.PROJECT / "labels" / "refs" / name
    out = args.out or hw.PROJECT / "labels" / f"b{args.batch}_targets.csv"
    schedule = read_schedule(hw.PROJECT / "schedule" / f"batch{args.batch}.csv")

    n_eps = extract_frames(root, frames_dir)
    auto = auto_suggest(schedule, frames_dir, refs_dir, n_eps)
    labels = read_labels(out)
    if args.auto_only:
        print(report(labels, auto, n_eps))
        flagged = sorted(ep for ep, a in auto.items() if a["auto_flag"] != "ok")
        print(f"flagged episodes: {flagged}")
        return

    wanted = {int(x) for x in args.episodes.split(",")} if args.episodes else None
    order = sorted(wanted & set(range(n_eps))) if wanted else [ep for ep in range(n_eps)
             if (args.all or not labels.get(ep, {}).get("source"))
             and (not args.only_flagged or auto[ep]["auto_flag"] != "ok")]  # fmt: skip
    if not order:
        print("nothing to review (use --all to see labelled episodes again)")
    else:
        Reviewer(schedule, auto, labels, frames_dir, out, order, args.scale).run()
    print(report(read_labels(out), auto, n_eps))
    print(f"labels: {out}")


if __name__ == "__main__":
    main()
