"""Generate balanced recording schedules (one CSV per batch) for the cluttered-scene design.

Each scene puts N items on the mat (default 6); each episode picks one of them, in the
scheduled order, into the scheduled bin. Bins are deliberately balanced, not the correct sort.

Hard constraints (asserted, per batch):
  * every item appears in exactly k = S*N/12 scenes and is picked k times, k/2 white, k/2 black
  * every scene has N/2 white picks (floor/ceil if N is odd)
  * every pick position has S/2 white picks (floor/ceil if S is odd)
Soft goals (optimised, then reported): each item's pick positions spread evenly (per batch and
in total), pair co-occurrence as even as possible (per batch and in total).

Usage:
  uv run --no-sync python vpsort/tools/make_schedule.py            # writes vpsort/schedule/batch{1,2}.csv
  uv run --no-sync python vpsort/tools/make_schedule.py --items-per-scene 3 --out /tmp/x
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hw import PROJECT, read_items  # noqa: E402

COLUMNS = ["episode_idx", "scene_id", "pick_order", "items_in_scene", "items_on_mat", "target_item", "bin"]
EPISODES_PER_BATCH = 120


# ----------------------------------------------------------------------------------------------
# Optimisation helpers
# ----------------------------------------------------------------------------------------------


def _pair_counts(scenes: list[list[str]]) -> Counter:
    c: Counter = Counter()
    for s in scenes:
        for a, b in itertools.combinations(sorted(s), 2):
            c[(a, b)] += 1
    return c


def _sq_dev(counter: Counter, keys, mean: float) -> float:
    return sum((counter[k] - mean) ** 2 for k in keys)


def _anneal(state, cost_fn, move_fn, rng: random.Random, iters: int, t0: float):
    """Generic simulated annealing. move_fn(state, rng) mutates and returns an undo callable."""
    cost = cost_fn(state)
    best_cost = cost
    best = _copy(state)
    for i in range(iters):
        t = t0 * (1 - i / iters) + 1e-9
        undo = move_fn(state, rng)
        if undo is None:
            continue
        new = cost_fn(state)
        if new <= cost or rng.random() < math.exp((cost - new) / t):
            cost = new
            if cost < best_cost:
                best_cost, best = cost, _copy(state)
                if best_cost == 0:
                    break
        else:
            undo()
    return best, best_cost


def _copy(state):
    return [list(x) for x in state]


# ----------------------------------------------------------------------------------------------
# Three stages: scene membership -> pick order -> bins
# ----------------------------------------------------------------------------------------------


def make_membership(items, n_scenes, n_per_scene, k, prev_pairs: Counter, rng) -> list[list[str]]:
    pairs = list(itertools.combinations(sorted(items), 2))
    mean_b = n_scenes * math.comb(n_per_scene, 2) / len(pairs)
    mean_t = mean_b + (sum(prev_pairs.values()) / len(pairs))

    # Random start that satisfies the "k appearances per item, no duplicates" constraint.
    while True:
        tokens = [it for it in items for _ in range(k)]
        rng.shuffle(tokens)
        scenes = [tokens[i * n_per_scene : (i + 1) * n_per_scene] for i in range(n_scenes)]
        if all(len(set(s)) == n_per_scene for s in scenes):
            break
        # repair duplicates by random swaps
        for _ in range(10000):
            bad = [i for i, s in enumerate(scenes) if len(set(s)) < n_per_scene]
            if not bad:
                break
            i = bad[0]
            dup = next(x for x in scenes[i] if scenes[i].count(x) > 1)
            j = rng.randrange(n_scenes)
            cand = [y for y in scenes[j] if y not in scenes[i]]
            if j == i or not cand or dup in scenes[j]:
                continue
            y = rng.choice(cand)
            scenes[i][scenes[i].index(dup)] = y
            scenes[j][scenes[j].index(y)] = dup
        if all(len(set(s)) == n_per_scene for s in scenes):
            break

    if n_per_scene == len(items):  # every scene holds every item: nothing to balance
        return scenes

    def cost(sc):
        pc = _pair_counts(sc)
        total = pc + prev_pairs
        return _sq_dev(pc, pairs, mean_b) + _sq_dev(total, pairs, mean_t)

    def move(sc, r):
        a, b = r.sample(range(n_scenes), 2)
        xa = [x for x in sc[a] if x not in sc[b]]
        yb = [y for y in sc[b] if y not in sc[a]]
        if not xa or not yb:
            return None
        x, y = r.choice(xa), r.choice(yb)
        ia, ib = sc[a].index(x), sc[b].index(y)
        sc[a][ia], sc[b][ib] = y, x

        def undo():
            sc[a][ia], sc[b][ib] = x, y

        return undo

    best, _ = _anneal(scenes, cost, move, rng, iters=60000, t0=2.0)
    return best


def make_order(scenes, items, n_per_scene, k, prev_pos: Counter, rng) -> list[list[str]]:
    """Permute each scene so every item's pick positions are spread evenly."""
    for s in scenes:
        rng.shuffle(s)
    n_scenes_total_batches = 1 + (sum(prev_pos.values()) // max(1, len(items) * k))
    mean_b = k / n_per_scene
    mean_t = mean_b * n_scenes_total_batches
    keys = [(it, p) for it in items for p in range(n_per_scene)]

    def cost(sc):
        c = Counter((it, p) for s in sc for p, it in enumerate(s))
        return _sq_dev(c, keys, mean_b) + _sq_dev(c + prev_pos, keys, mean_t)

    def move(sc, r):
        i = r.randrange(len(sc))
        a, b = r.sample(range(n_per_scene), 2)
        sc[i][a], sc[i][b] = sc[i][b], sc[i][a]

        def undo():
            sc[i][a], sc[i][b] = sc[i][b], sc[i][a]

        return undo

    best, _ = _anneal(scenes, cost, move, rng, iters=20000, t0=1.0)
    return best


def make_bins(scenes, items, n_per_scene, k, rng) -> list[list[str]]:
    """Assign white/black to every pick: exact balance per item, per scene and per pick position."""
    n_scenes = len(scenes)
    t_item, t_scene, t_pos = k / 2, n_per_scene / 2, n_scenes / 2

    def dev(x, t):  # 0 when x is the integer target or floor/ceil of a half target
        d = abs(x - t)
        return 0.0 if d <= 0.5 and (t != int(t) or d == 0) else d * d

    def hard(bins):
        w_item, w_scene, w_pos = Counter(), Counter(), Counter()
        for i, s in enumerate(scenes):
            for p, it in enumerate(s):
                if bins[i][p] == 1:
                    w_item[it] += 1
                    w_scene[i] += 1
                    w_pos[p] += 1
        return (
            sum(dev(w_item[it], t_item) for it in items)
            + sum(dev(w_scene[i], t_scene) for i in range(n_scenes))
            + sum(dev(w_pos[p], t_pos) for p in range(n_per_scene))
        )

    def soft(bins):  # each item's white picks spread over pick positions
        c = Counter((it, p) for i, s in enumerate(scenes) for p, it in enumerate(s) if bins[i][p] == 1)
        return sum((c[(it, p)] - k / 2 / n_per_scene) ** 2 for it in items for p in range(n_per_scene))

    def cost(bins):
        return 100 * hard(bins) + soft(bins)

    def move(bins, r):
        i, j = r.randrange(n_scenes), r.randrange(n_scenes)
        a, b = r.randrange(n_per_scene), r.randrange(n_per_scene)
        if bins[i][a] == bins[j][b]:
            return None
        bins[i][a], bins[j][b] = bins[j][b], bins[i][a]

        def undo():
            bins[i][a], bins[j][b] = bins[j][b], bins[i][a]

        return undo

    for _attempt in range(20):
        start = [[(p + i) % 2 for p in range(n_per_scene)] for i in range(n_scenes)]
        best, _ = _anneal(start, cost, move, rng, iters=40000, t0=5.0)
        if hard(best) == 0:
            return [["white" if b else "black" for b in row] for row in best]
    raise RuntimeError("could not satisfy the bin balance constraints; try another --seed")


# ----------------------------------------------------------------------------------------------
# Build, validate, report
# ----------------------------------------------------------------------------------------------


def build(items: list[str], n_per_scene: int, n_batches: int, seed: int) -> list[list[dict]]:
    if EPISODES_PER_BATCH % n_per_scene:
        raise ValueError(f"--items-per-scene must divide {EPISODES_PER_BATCH}")
    n_scenes = EPISODES_PER_BATCH // n_per_scene
    if (n_scenes * n_per_scene) % len(items):
        raise ValueError("picks per batch must be a multiple of the number of items")
    k = n_scenes * n_per_scene // len(items)
    if k % 2:
        raise ValueError(f"each item gets {k} picks per batch; need an even number for 50/50 bins")

    prev_pairs, prev_pos = Counter(), Counter()
    batches = []
    for b in range(1, n_batches + 1):
        rng = random.Random(seed * 1000 + b)
        scenes = make_membership(items, n_scenes, n_per_scene, k, prev_pairs, rng)
        scenes = make_order(scenes, items, n_per_scene, k, prev_pos, rng)
        bins = make_bins(scenes, items, n_per_scene, k, rng)
        prev_pairs += _pair_counts(scenes)
        prev_pos += Counter((it, p) for s in scenes for p, it in enumerate(s))
        rows, idx = [], 0
        for si, (s, bs) in enumerate(zip(scenes, bins, strict=True)):
            for p, (it, bn) in enumerate(zip(s, bs, strict=True)):
                rows.append(
                    {
                        "episode_idx": idx,
                        "scene_id": f"b{b}-s{si:02d}",
                        "pick_order": p + 1,
                        "items_in_scene": ";".join(sorted(s)),
                        "items_on_mat": ";".join(sorted(s[p:])),
                        "target_item": it,
                        "bin": bn,
                    }
                )
                idx += 1
        validate(rows, items, n_per_scene)
        batches.append(rows)
    return batches


def validate(rows: list[dict], items: list[str], n_per_scene: int) -> None:
    n_scenes = len(rows) // n_per_scene
    k = len(rows) // len(items)
    picks = Counter(r["target_item"] for r in rows)
    white = Counter(r["target_item"] for r in rows if r["bin"] == "white")
    assert all(picks[it] == k for it in items), f"picks per item {picks}"
    assert all(white[it] == k // 2 for it in items), f"white per item {white}"
    scenes: dict[str, list[dict]] = {}
    for r in rows:
        scenes.setdefault(r["scene_id"], []).append(r)
    assert len(scenes) == n_scenes
    for sid, rs in scenes.items():
        names = [r["target_item"] for r in rs]
        assert len(set(names)) == n_per_scene, f"{sid}: duplicate item"
        assert [r["pick_order"] for r in rs] == list(range(1, n_per_scene + 1))
        assert all(r["items_in_scene"] == ";".join(sorted(names)) for r in rs)
        w = sum(r["bin"] == "white" for r in rs)
        assert math.floor(n_per_scene / 2) <= w <= math.ceil(n_per_scene / 2), f"{sid}: {w} white"
    for p in range(1, n_per_scene + 1):
        w = sum(r["bin"] == "white" for r in rows if r["pick_order"] == p)
        assert math.floor(n_scenes / 2) <= w <= math.ceil(n_scenes / 2), f"position {p}: {w} white"
    assert [r["episode_idx"] for r in rows] == list(range(len(rows)))


def report(batches: list[list[dict]], items: list[str], n_per_scene: int) -> str:
    out = []
    allrows = [r for rows in batches for r in rows]
    out.append(f"Items: {len(items)} | items per scene: {n_per_scene} | batches: {len(batches)} "
               f"| episodes: {len(allrows)}\n")
    head = "item".ljust(16) + "".join(f"b{b + 1}:W b{b + 1}:B  " for b in range(len(batches))) + "total W/B"
    out.append("Picks per item x bin x batch\n" + head)
    for it in items:
        line = it.ljust(16)
        for rows in batches:
            w = sum(1 for r in rows if r["target_item"] == it and r["bin"] == "white")
            bl = sum(1 for r in rows if r["target_item"] == it and r["bin"] == "black")
            line += f"{w:5d}{bl:5d}  "
        tw = sum(1 for r in allrows if r["target_item"] == it and r["bin"] == "white")
        tb = sum(1 for r in allrows if r["target_item"] == it and r["bin"] == "black")
        out.append(line + f"   {tw}/{tb}")

    out.append("\nPick position per item (counts for positions 1..N), per batch | total")
    for it in items:
        per = []
        for rows in batches + [allrows]:
            c = Counter(int(r["pick_order"]) for r in rows if r["target_item"] == it)
            per.append(" ".join(str(c[p]) for p in range(1, n_per_scene + 1)))
        out.append(it.ljust(16) + " | ".join(per))
    for name, rows in [(f"batch {i + 1}", r) for i, r in enumerate(batches)] + [("total", allrows)]:
        c = Counter((r["target_item"], int(r["pick_order"])) for r in rows)
        vals = [c[(it, p)] for it in items for p in range(1, n_per_scene + 1)]
        out.append(f"  {name}: item x position count min {min(vals)}, max {max(vals)}")

    out.append("\nWhite picks per pick position (per batch)")
    for i, rows in enumerate(batches):
        c = Counter(int(r["pick_order"]) for r in rows if r["bin"] == "white")
        n = Counter(int(r["pick_order"]) for r in rows)
        out.append(f"  batch {i + 1}: " + "  ".join(f"pos{p}: {c[p]}/{n[p]}" for p in range(1, n_per_scene + 1)))

    out.append("\nCo-occurrence (times two items share a scene)")
    pairs = list(itertools.combinations(sorted(items), 2))
    total = Counter()
    for i, rows in enumerate(batches):
        scenes = {r["scene_id"]: r["items_in_scene"].split(";") for r in rows}
        pc = _pair_counts(list(scenes.values()))
        total += pc
        vals = [pc[p] for p in pairs]
        out.append(f"  batch {i + 1}: min {min(vals)}, max {max(vals)}, histogram {dict(sorted(Counter(vals).items()))}")
    vals = [total[p] for p in pairs]
    out.append(f"  total:   min {min(vals)}, max {max(vals)}, histogram {dict(sorted(Counter(vals).items()))}")

    out.append("\nWhite picks per scene")
    for i, rows in enumerate(batches):
        c = Counter(r["scene_id"] for r in rows if r["bin"] == "white")
        scenes = sorted({r["scene_id"] for r in rows})
        out.append(f"  batch {i + 1}: {dict(sorted(Counter(c[s] for s in scenes).items()))} (white count: scenes)")
    return "\n".join(out)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_schedule(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["episode_idx"] = int(r["episode_idx"])
        r["pick_order"] = int(r["pick_order"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, default=PROJECT / "items_seen.csv")
    ap.add_argument("--items-per-scene", type=int, default=6)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", type=Path, default=PROJECT / "schedule")
    args = ap.parse_args()

    items = [r["item_id"] for r in read_items(args.items)]
    batches = build(items, args.items_per_scene, args.batches, args.seed)
    for b, rows in enumerate(batches, start=1):
        write_csv(rows, args.out / f"batch{b}.csv")
    text = report(batches, items, args.items_per_scene)
    (args.out / "report.txt").write_text(text + "\n")
    print(text)
    print(f"\nWrote {', '.join(str(args.out / f'batch{b}.csv') for b in range(1, args.batches + 1))} "
          f"and {args.out / 'report.txt'} (seed {args.seed})")


if __name__ == "__main__":
    main()
