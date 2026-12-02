"""vpsort Colab training helper: one run per notebook (see make_notebooks.py).

What it does, in notebook order:
  hardware()            GPU / VRAM / bf16 / CPU / RAM of this runtime
  install()             lerobot at the pinned commit + extras + the SmolVLA fp32 patch, then the dtype check
  stage_data(run)       Drive zip -> local disk (or /dev/shm when it fits)
  probe(run)            short lerobot-train runs at two batch sizes -> linear VRAM fit -> verified batch
  plan(run, probe)      batch, lr, steps, workers, prefetch, hours, compute units
  launch(run, plan)     background lerobot-train + metrics CSV + console log + system sampler
                        + checkpoint sync to Drive + Trackio sync to Drive
  dashboard()/live_plot()  live view

Everything a run writes to Drive goes under MyDrive/vpsort/{ckpt,metrics,trackio}/<run>..., so several Colab
sessions (one notebook each) never touch each other's files. Datasets never go to the Hugging Face Hub.

The pure functions (log parsing, batch fit, planning, command building) have no Colab dependency and are
unit-tested in vpsort/tests/test_vptrain.py.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

LEROBOT_REPO = "https://github.com/huggingface/lerobot.git"
LEROBOT_COMMIT = "0793738cefde81a8354e9730c4dce0d0259280fa"  # the commit the local datasets/tools were built with
EXTRAS = "training,smolvla,multi_task_dit,diffusion"

LOCAL = Path("/content")
# The env overrides exist for the local end-to-end test; on Colab the defaults apply.
DRIVE = Path(os.environ.get("VPSORT_DRIVE", "/content/drive/MyDrive/vpsort"))
LEROBOT_DIR = Path(os.environ.get("VPSORT_LEROBOT_DIR", str(LOCAL / "lerobot")))
CODE_DIR = LOCAL / "vpsort_colab"  # vpsort_colab.zip unpacked here (colab/, patches/, tools/)
OUTPUTS = Path(os.environ.get("VPSORT_OUTPUTS", str(LOCAL / "outputs")))  # lerobot output dirs
RUNSTATE = Path(os.environ.get("VPSORT_RUNSTATE", str(LOCAL / "vpsort_runs")))  # pid, console log, local metrics
PROBES = LOCAL / "probes"
TRACKIO_LOCAL = Path(os.environ.get("VPSORT_TRACKIO", str(LOCAL / "trackio")))
COMPLETE = ".vpsort_complete"  # written last into a Drive checkpoint folder once every file is copied
TRACKIO_PROJECT = "vpsort"

FRAME_BYTES = 480 * 640 * 3  # one decoded uint8 camera frame
VRAM_FRACTION = 0.85  # target for torch.cuda.max_memory_allocated (reserved memory sits above it)
WORKER_RAM_GB = 0.8  # rough per-worker overhead (decoder cache, python, torch)
SEED = 1000


# --------------------------------------------------------------------------------------------- runs
@dataclass(frozen=True)
class RunSpec:
    name: str
    dataset: str  # folder under the data root, repo_id local/<dataset>
    split: str  # key in meta/vpsort_splits.json: all | white | black
    policy_args: tuple[str, ...]
    base_batch: int  # batch the policy preset's lr belongs to
    base_lr: float
    lr_flags: tuple[str, ...]  # flags that get the scaled lr
    batch_cap: int
    epochs: float
    frames_per_sample: int  # decoded camera frames per sample (cameras x observation steps)
    probe_batches: tuple[int, int]
    scheduler: str = "none"  # none | smolvla (warmup + cosine decay sized to the run)
    gpu_hint: str = "L4"


ACT_ARGS = ("--policy.type=act",)
DIFFUSION_ARGS = ("--policy.type=diffusion", "--policy.resize_shape=[240,320]")
SMOLVLA_ARGS = (
    "--policy.path=lerobot/smolvla_base",
    '--rename_map={"observation.images.scene": "observation.images.camera1", '
    '"observation.images.wrist": "observation.images.camera2"}',
)
DIT_ARGS = (
    "--policy.type=multi_task_dit",
    "--policy.image_resize_shape=[240,240]",
    "--policy.image_crop_shape=[224,224]",
)

RUNS: dict[str, RunSpec] = {
    r.name: r
    for r in [
        RunSpec("smolvla_vp", "vp_marked_360", "all", SMOLVLA_ARGS, 64, 1e-4, ("--policy.optimizer_lr",),
                256, 10, 2, (16, 48), scheduler="smolvla", gpu_hint="G4"),
        RunSpec("act_white_vp", "vp_marked_360", "white", ACT_ARGS, 8, 1e-5,
                ("--policy.optimizer_lr", "--policy.optimizer_lr_backbone"), 128, 25, 2, (8, 32)),
        RunSpec("act_black_vp", "vp_marked_360", "black", ACT_ARGS, 8, 1e-5,
                ("--policy.optimizer_lr", "--policy.optimizer_lr_backbone"), 128, 25, 2, (8, 32)),
        RunSpec("act_mono", "vp_e2e_360", "all", ACT_ARGS, 8, 1e-5,
                ("--policy.optimizer_lr", "--policy.optimizer_lr_backbone"), 128, 25, 2, (8, 32)),
        RunSpec("diffusion_white_vp", "vp_marked_360", "white", DIFFUSION_ARGS, 64, 1e-4,
                ("--policy.optimizer_lr",), 256, 30, 4, (16, 64)),
        RunSpec("diffusion_black_vp", "vp_marked_360", "black", DIFFUSION_ARGS, 64, 1e-4,
                ("--policy.optimizer_lr",), 256, 30, 4, (16, 64)),
        RunSpec("multi_task_dit_vp", "vp_marked_360", "all", DIT_ARGS, 320, 2e-5, ("--policy.optimizer_lr",),
                320, 20, 4, (32, 96), gpu_hint="G4"),
    ]
}  # fmt: skip


# -------------------------------------------------------------------------------------- log parsing
_SUFFIX = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
_TOKEN = re.compile(r"([A-Za-z][A-Za-z0-9_/]*):(-?[0-9]+(?:\.[0-9]*)?(?:e[-+]?[0-9]+)?)([KMBT]?)(?=\s|$)")


def parse_log_line(line: str) -> dict[str, float] | None:
    """One lerobot-train metrics line -> {name: value}; None for other lines.

    The line looks like `step:2K smpl:16K ep:40 epch:0.13 loss:0.512 grdn:3.1 lr:1.0e-05 data_s:0.010 ...
    smp/s:640 mem_gb:3.21` (lerobot_train.py, MetricsTracker.__str__). step/smpl/ep are rounded to K/M, so the
    exact step comes from the caller's counter, not from this line.
    """
    if "step:" not in line or "smpl:" not in line or "loss:" not in line:
        return None
    out: dict[str, float] = {}
    for name, num, suf in _TOKEN.findall(line[line.index("step:") :]):
        try:
            out[name] = float(num) * _SUFFIX[suf]
        except ValueError:
            continue
    return out or None


def is_oom(text: str) -> bool:
    return ("CUDA out of memory" in text or "OutOfMemoryError" in text or "CUBLAS_STATUS_ALLOC_FAILED" in text
            or "killed by signal: Killed" in text or "killed by signal: Bus error" in text)  # host RAM / shm


# ------------------------------------------------------------------------------------ batch + plan
def fit_batch(points: list[tuple[int, float]], vram_gb: float, fraction: float = VRAM_FRACTION,
              multiple: int = 8) -> tuple[int, float, float]:
    """Largest batch (multiple of `multiple`) with predicted peak memory <= fraction * vram.

    points: [(batch, peak_mem_gb), ...] from probe runs (at least two different batches).
    Returns (batch, intercept_gb, gb_per_sample)."""
    pts = sorted({b: m for b, m in points}.items())
    if len(pts) < 2:
        raise ValueError("need two probe batch sizes")
    (b1, m1), (b2, m2) = pts[0], pts[-1]
    slope = max((m2 - m1) / (b2 - b1), 1e-6)
    intercept = m1 - slope * b1
    best = int(((fraction * vram_gb - intercept) / slope) // multiple * multiple)
    return max(best, multiple), intercept, slope


def scaled_lr(base_lr: float, base_batch: int, batch: int, max_factor: float = 4.0) -> float:
    """Square-root lr scaling with the batch, at most max_factor x the preset."""
    return base_lr * min(max_factor, math.sqrt(batch / base_batch))


def choose_workers(cpus: int, ram_free_gb: float | None = None, batch: int = 0, frames_per_sample: int = 0,
                   ram_fraction: float = 0.5, min_prefetch: int = 2) -> int:
    """CPUs - 1, reduced until `min_prefetch` queued batches per worker fit in ram_fraction of the free RAM.

    Big batches x many workers x prefetch 2 can exceed host RAM (diffusion, batch 592, 11 workers ~ 50 GB of
    queued frames on an 83 GB A100 VM -> the kernel SIGKILLed the run without a traceback)."""
    w = max(2, cpus - 1)
    if ram_free_gb is None or batch <= 0:
        return w
    per_worker = min_prefetch * batch * frames_per_sample * FRAME_BYTES / 1e9 + WORKER_RAM_GB
    return int(max(2, min(w, (ram_fraction * ram_free_gb) // per_worker)))


def choose_prefetch(ram_free_gb: float, workers: int, batch: int, frames_per_sample: int,
                    ram_fraction: float = 0.5, lo: int = 2, hi: int = 8) -> int:
    """Largest prefetch_factor whose queued batches fit in ram_fraction of the free RAM."""
    budget = ram_fraction * ram_free_gb - workers * WORKER_RAM_GB
    per_batch_gb = batch * frames_per_sample * FRAME_BYTES / 1e9
    n = int(budget // (workers * per_batch_gb)) if per_batch_gb > 0 else hi
    return int(min(hi, max(lo, n)))


@dataclass
class Plan:
    run: str
    batch: int
    lr: float
    steps: int
    save_freq: int
    log_freq: int
    workers: int
    prefetch: int
    warmup: int | None
    frames: int
    epochs: float
    smp_s: float
    est_hours: float
    est_cu: float | None
    capped_by: str  # vram | cap | override
    time_limited: bool
    notes: list[str] = field(default_factory=list)


def make_plan(spec: RunSpec, batch: int, capped_by: str, frames: int, smp_s: float, hw: dict,
              epochs: float | None = None, time_budget_h: float | None = None,
              cu_per_hour: float | None = None) -> Plan:
    epochs = spec.epochs if epochs is None else epochs
    steps = math.ceil(epochs * frames / batch)
    time_limited = False
    if time_budget_h and smp_s > 0:
        max_steps = int(time_budget_h * 3600 * smp_s / batch)
        if max_steps < steps:
            steps, time_limited = max_steps, True
    steps = max(steps, 100)
    lr = scaled_lr(spec.base_lr, spec.base_batch, batch)
    warmup = max(100, round(0.05 * steps)) if spec.scheduler == "smolvla" else None
    workers = choose_workers(hw["cpus"], hw["ram_free_gb"], batch, spec.frames_per_sample)
    prefetch = choose_prefetch(hw["ram_free_gb"], workers, batch, spec.frames_per_sample)
    hours = steps * batch / smp_s / 3600 if smp_s > 0 else float("nan")
    notes = []
    if time_limited:
        notes.append(f"steps cut to fit TIME_BUDGET_H={time_budget_h} ({steps * batch / frames:.1f} epochs)")
    return Plan(run=spec.name, batch=batch, lr=lr, steps=steps, save_freq=max(1, math.ceil(steps / 4)),
                log_freq=50 if steps >= 2000 else 10, workers=workers, prefetch=prefetch, warmup=warmup,
                frames=frames, epochs=steps * batch / frames, smp_s=smp_s, est_hours=hours,
                est_cu=hours * cu_per_hour if cu_per_hour else None, capped_by=capped_by,
                time_limited=time_limited, notes=notes)  # fmt: skip


# ------------------------------------------------------------------------------------- command
def build_cmd(spec: RunSpec, data_root: Path, episodes: list[int] | None, *, batch: int, steps: int,
              lr: float, workers: int, prefetch: int, log_freq: int, save_freq: int, warmup: int | None,
              output_dir: Path, trackio: bool = True, save_checkpoint: bool = True,
              aug_backend: str = "gpu") -> list[str]:
    cmd = [
        "lerobot-train",
        f"--dataset.repo_id=local/{spec.dataset}",
        f"--dataset.root={data_root / spec.dataset}",
        "--dataset.image_transforms.enable=true",
        f"--dataset.image_transforms.backend={aug_backend}",
        *spec.policy_args,
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--batch_size={batch}",
        f"--steps={steps}",
        f"--num_workers={workers}",
        f"--prefetch_factor={prefetch}",
        f"--log_freq={log_freq}",
        f"--save_freq={save_freq}",
        f"--save_checkpoint={'true' if save_checkpoint else 'false'}",
        f"--seed={SEED}",
        "--accelerator.mixed_precision=bf16",
        f"--output_dir={output_dir}",
        f"--job_name={spec.name}",
    ]
    if episodes is not None:
        cmd.append("--dataset.episodes=[" + ",".join(str(e) for e in episodes) + "]")
    cmd += [f"{flag}={lr:.3e}" for flag in spec.lr_flags]
    if spec.scheduler == "smolvla":
        cmd += [f"--policy.scheduler_warmup_steps={warmup}", f"--policy.scheduler_decay_steps={steps}"]
    if trackio:
        cmd += ["--trackio.enable=true", f"--trackio.project={TRACKIO_PROJECT}", f"--trackio.run_name={spec.name}"]
    return cmd


def resume_cmd(config_path: Path) -> list[str]:
    return ["lerobot-train", f"--config_path={config_path}", "--resume=true"]


# ---------------------------------------------------------------------------------- data + splits
def read_splits(data_root: Path, spec: RunSpec) -> tuple[list[int] | None, int]:
    """(episodes or None for the whole dataset, number of frames) from meta/vpsort_splits.json."""
    s = json.loads((data_root / spec.dataset / "meta" / "vpsort_splits.json").read_text())[spec.split]
    return (None if spec.split == "all" else list(s["episodes"])), int(s["frames"])


# ============================================================================ Colab-only below here
def sh(cmd: str, check: bool = True) -> str:
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
    return p.stdout


def hardware() -> dict:
    import psutil
    import torch

    hw = {"gpu": None, "vram_gb": 0.0, "bf16": False, "cpus": os.cpu_count() or 1,
          "ram_total_gb": psutil.virtual_memory().total / 1e9, "ram_free_gb": psutil.virtual_memory().available / 1e9,
          "disk_free_gb": shutil.disk_usage(str(LOCAL)).free / 1e9,
          "shm_free_gb": shutil.disk_usage("/dev/shm").free / 1e9 if Path("/dev/shm").exists() else 0.0}  # fmt: skip
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        hw.update(gpu=p.name, vram_gb=p.total_memory / 1e9, bf16=torch.cuda.is_bf16_supported())
    return hw


def print_hardware(hw: dict) -> None:
    print(f"GPU  {hw['gpu']}  {hw['vram_gb']:.1f} GB  bf16={hw['bf16']}")
    print(f"CPU  {hw['cpus']} cores   RAM {hw['ram_total_gb']:.1f} GB total / {hw['ram_free_gb']:.1f} GB free   "
          f"disk {hw['disk_free_gb']:.0f} GB free   /dev/shm {hw['shm_free_gb']:.1f} GB free")
    if not hw["gpu"]:
        print("!! no GPU: Runtime > Change runtime type > L4 or G4")
    elif not hw["bf16"]:
        print("!! this GPU has no bf16; the runs are set up for bf16 autocast (use L4 / G4 / A100 / H100)")


def install() -> None:
    """lerobot at the pinned commit, extras, SmolVLA fp32 patch, dtype check. Idempotent."""
    if not (LEROBOT_DIR / ".git").exists():
        sh(f"git clone -q {LEROBOT_REPO} {LEROBOT_DIR}")
    sh(f"cd {LEROBOT_DIR} && git fetch -q origin {LEROBOT_COMMIT} || true", check=False)
    sh(f"cd {LEROBOT_DIR} && git checkout -q {LEROBOT_COMMIT}")
    patch = CODE_DIR / "patches" / "smolvla_fp32_expert.patch"
    applied = sh(f"cd {LEROBOT_DIR} && git apply --reverse --check {patch} 2>/dev/null && echo yes", check=False)
    if "yes" not in applied:
        sh(f"cd {LEROBOT_DIR} && git apply {patch}")
    print("patch: SmolVLA fp32 expert applied")
    marker = LEROBOT_DIR / ".vpsort_installed"
    if marker.exists() and marker.read_text() == f"{LEROBOT_COMMIT} {EXTRAS}":
        print("pip: already installed in this session")
    else:
        sh("apt-get -qq install -y ffmpeg > /dev/null", check=False)
        print("pip install (takes a few minutes) ...")
        sh(f"cd {LEROBOT_DIR} && pip install -q -e '.[{EXTRAS}]'")
        marker.write_text(f"{LEROBOT_COMMIT} {EXTRAS}")
    print(sh("pip show lerobot | head -2") + sh("which lerobot-train"))


def check_smolvla_dtype() -> None:
    out = sh(f"cd {LEROBOT_DIR} && python {CODE_DIR / 'tools' / 'check_smolvla_dtype.py'} 2>&1", check=False)
    verdict = [line for line in out.splitlines() if "VERDICT" in line or "trainable dtypes" in line]
    print("\n".join(verdict))
    if not any("not bf16" in line for line in verdict):
        raise RuntimeError("SmolVLA trainable params are still bf16 -> the fp32 patch did not take effect")


def stage_data(spec: RunSpec, hw: dict) -> Path:
    """Unzip MyDrive/vpsort/<dataset>.zip to /dev/shm (if it fits twice over) or /content/data."""
    zip_path = DRIVE / f"{spec.dataset}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"{zip_path} missing: upload datasets/upload/{spec.dataset}.zip to MyDrive/vpsort/")
    size_gb = zip_path.stat().st_size / 1e9
    root = Path("/dev/shm/data") if hw["shm_free_gb"] > 2.5 * size_gb and hw["ram_free_gb"] > 4 * size_gb + 20 \
        else LOCAL / "data"  # fmt: skip
    if (root / spec.dataset / "meta" / "info.json").exists():
        print(f"data already staged: {root / spec.dataset}")
        return root
    root.mkdir(parents=True, exist_ok=True)
    t = time.time()
    local_zip = LOCAL / zip_path.name
    shutil.copy(zip_path, local_zip)  # Drive FUSE -> local first; unzip from Drive directly is slow
    sh(f"cd {root} && unzip -q -o {local_zip}")
    local_zip.unlink()
    print(f"data: {root / spec.dataset}  ({size_gb:.1f} GB zip, {time.time() - t:.0f} s)")
    return root


# ----------------------------------------------------------------------------------------- probe
def _run_short(cmd: list[str], log_path: Path, timeout_s: int) -> tuple[list[dict], str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TRACKIO_DIR": str(TRACKIO_LOCAL)}
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_s, env=env, cwd=str(LEROBOT_DIR))
        text = p.stdout + p.stderr
        if p.returncode != 0 and "Traceback" not in text:  # SIGKILL from the kernel OOM killer: no traceback
            text += f"\n[killed: exit code {p.returncode}, no traceback -> host RAM out of memory]"
    except subprocess.TimeoutExpired as e:
        text = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        text += "\n[probe timeout]"
    log_path.write_text(text)
    rows = [r for r in (parse_log_line(line) for line in text.splitlines()) if r]
    return rows, text


def _summ(rows: list[dict]) -> dict:
    tail = rows[2:] if len(rows) > 3 else rows  # first steps include cudnn autotune / worker start-up
    def avg(k):  # noqa: E306
        v = [r[k] for r in tail if k in r]
        return sum(v) / len(v) if v else float("nan")
    return {"mem_gb": max((r.get("mem_gb", 0.0) for r in rows), default=float("nan")),
            "smp_s": avg("smp/s"), "data_s": avg("data_s"), "updt_s": avg("updt_s"), "n": len(rows)}  # fmt: skip


def probe(spec: RunSpec, hw: dict, data_root: Path, max_batch_override: int | None = None,
          aug_backend: str = "gpu", use_cache: bool = True) -> dict:
    """Two short runs -> VRAM fit -> one verification run at the chosen batch. Cached on Drive per GPU."""
    cache = DRIVE / "metrics" / f"probe_{spec.name}.json"
    if use_cache and cache.exists():
        c = json.loads(cache.read_text())
        if c.get("gpu") == hw["gpu"] and c.get("max_batch_override") == max_batch_override:
            print(f"probe: cached result for {hw['gpu']} -> batch {c['batch']} ({cache})")
            return c
    episodes, _ = read_splits(data_root, spec)

    def short(batch: int, steps: int, tag: str) -> dict:
        workers = choose_workers(hw["cpus"], hw["ram_free_gb"], batch, spec.frames_per_sample)
        prefetch = choose_prefetch(hw["ram_free_gb"], workers, batch, spec.frames_per_sample)
        cmd = build_cmd(spec, data_root, episodes, batch=batch, steps=steps, lr=spec.base_lr, workers=workers,
                        prefetch=prefetch, log_freq=1, save_freq=10**9, warmup=10, trackio=False,
                        save_checkpoint=False, output_dir=PROBES / f"{spec.name}_{tag}_{batch}",
                        aug_backend=aug_backend)  # fmt: skip
        shutil.rmtree(PROBES / f"{spec.name}_{tag}_{batch}", ignore_errors=True)
        t = time.time()
        rows, text = _run_short(cmd, DRIVE / "metrics" / "probe_logs" / f"{spec.name}_{tag}_{batch}.log", 1800)
        s = _summ(rows)
        oom = is_oom(text) or (tag == "verify" and not rows and "[killed:" in text)
        s.update(batch=batch, oom=oom, seconds=round(time.time() - t), ok=bool(rows) and not oom, workers=workers)
        print(f"  {tag:6s} batch {batch:4d}: " + ("OUT OF MEMORY -> smaller batch" if s["oom"] else
              f"mem {s['mem_gb']:.2f} GB  {s['smp_s']:.0f} smp/s  data_s {s['data_s']:.3f}  updt_s {s['updt_s']:.3f}"
              if rows else "no metrics lines (see probe log on Drive)") + f"  ({s['seconds']} s)")  # fmt: skip
        if not rows and not s["oom"]:
            raise RuntimeError(f"probe run failed; log: {DRIVE / 'metrics' / 'probe_logs'}\n{text[-2500:]}")
        return s

    print(f"probe {spec.name} on {hw['gpu']} ({hw['vram_gb']:.0f} GB):")
    b1, b2 = spec.probe_batches
    p1, p2 = short(b1, 6, "fit"), short(b2, 6, "fit")
    if p2["oom"]:
        raise RuntimeError(f"OOM already at probe batch {b2}; lower RunSpec.probe_batches")
    fitted, intercept, slope = fit_batch([(b1, p1["mem_gb"]), (b2, p2["mem_gb"])], hw["vram_gb"])
    cap = max_batch_override or spec.batch_cap
    batch, capped_by = (fitted, "vram") if fitted <= cap else (cap, "override" if max_batch_override else "cap")
    for _ in range(4):
        v = short(batch, 30, "verify")
        if v["ok"]:
            break
        batch = max(8, int(batch * 0.75) // 8 * 8)
        capped_by = "vram"
    else:
        raise RuntimeError("could not find a batch that fits")
    pred = intercept + slope * batch
    res = {"run": spec.name, "gpu": hw["gpu"], "vram_gb": hw["vram_gb"], "batch": batch, "capped_by": capped_by,
           "fitted_max_batch": fitted, "intercept_gb": intercept, "gb_per_sample": slope, "pred_mem_gb": pred,
           "verify": v, "fit_points": [p1, p2], "max_batch_override": max_batch_override,
           "workers": v["workers"], "time": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(res, indent=2))
    print(f"  -> batch {batch} ({capped_by}; VRAM fit allows {fitted}); predicted {pred:.1f} GB, "
          f"measured {v['mem_gb']:.1f} GB of {hw['vram_gb']:.0f} GB")
    if capped_by == "cap" and v["mem_gb"] < 0.5 * hw["vram_gb"]:
        print(f"  note: capped at {cap}; {hw['vram_gb'] - v['mem_gb']:.0f} GB VRAM unused -> a cheaper GPU would do"
              " (or set MAX_BATCH_OVERRIDE)")
    if v["data_s"] > v["updt_s"]:
        print(f"  note: data loading ({v['data_s']:.3f} s) > update ({v['updt_s']:.3f} s): CPU/video-decode bound,"
              " a larger batch will not speed this run up")
    return res


def plan(spec: RunSpec, hw: dict, data_root: Path, probe_res: dict, epochs: float | None = None,
         time_budget_h: float | None = None, cu_per_hour: float | None = None) -> Plan:
    _, frames = read_splits(data_root, spec)
    p = make_plan(spec, probe_res["batch"], probe_res["capped_by"], frames, probe_res["verify"]["smp_s"], hw,
                  epochs=epochs, time_budget_h=time_budget_h, cu_per_hour=cu_per_hour)  # fmt: skip
    print(f"plan {spec.name}: batch {p.batch} ({p.capped_by}), lr {p.lr:.2e}, {p.steps} steps "
          f"= {p.epochs:.1f} epochs of {p.frames} frames, save every {p.save_freq}, workers {p.workers}, "
          f"prefetch {p.prefetch}" + (f", warmup {p.warmup}" if p.warmup else ""))
    print(f"     ~{p.est_hours:.2f} h at {p.smp_s:.0f} samples/s" + (f"  ~{p.est_cu:.0f} compute units" if p.est_cu
          else "  (set CU_PER_HOUR for a compute-unit estimate)"))  # fmt: skip
    for n in p.notes:
        print("     note:", n)
    return p


# ---------------------------------------------------------------------------------------- launch
# Training and its watcher run as *detached* processes (own session, output to files, not pipes), so a notebook
# kernel restart or a crashed cell never stops training, metrics or the Drive sync. The notebook only reads
# files: attach(run) gives a handle again after a restart. Every Drive write copies file *contents* only
# (chmod/utime on the Drive mount can fail) through a .part file, and every sync step catches and logs its errors
# (RUNSTATE/<run>/watch.log, mirrored to MyDrive/vpsort/metrics/<run>.watch.log) instead of dying.


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _copy_tree(src: Path, dst: Path) -> int:
    n = 0
    for f in sorted(src.rglob("*")):
        if f.is_file() and not f.name.endswith(".part"):
            _copy_file(f, dst / f.relative_to(src))
            n += 1
    return n


def _resumable(d: Path) -> bool:
    ts = d / "training_state"
    return (d / "pretrained_model" / "train_config.json").exists() and (
        (ts / COMPLETE).exists() or ((ts / "training_step.json").exists() and not any(ts.glob("*.part")))
    )


def latest_drive_checkpoint(run: str) -> Path | None:
    """Newest Drive checkpoint that still has its full training_state (i.e. can be resumed)."""
    base = DRIVE / "ckpt" / run
    steps = sorted((d for d in base.glob("[0-9]*") if d.name.isdigit() and _resumable(d)), key=lambda d: int(d.name))
    return steps[-1] if steps else None


def restore_for_resume(run: str) -> Path | None:
    """Copy the newest resumable Drive checkpoint into the local output dir; returns its train_config.json."""
    src = latest_drive_checkpoint(run)
    if src is None:
        return None
    dst = OUTPUTS / run / "checkpoints" / src.name
    if not (dst / "training_state" / "training_step.json").exists():
        _copy_tree(src / "pretrained_model", dst / "pretrained_model")
        _copy_tree(src / "training_state", dst / "training_state")
    last = OUTPUTS / run / "checkpoints" / "last"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(src.name)
    print(f"resume: restored step {int(src.name)} from {src}")
    return dst / "pretrained_model" / "train_config.json"


def sync_checkpoints(run: str, done: set[str] | None = None, log=print) -> set[str]:
    """One pass: copy every finished local checkpoint to Drive. pretrained_model/ for every step, training_state/
    only for the newest (older Drive copies lose theirs, so Drive keeps a single resumable checkpoint)."""
    done = set() if done is None else done
    local, drive = OUTPUTS / run / "checkpoints", DRIVE / "ckpt" / run
    last = local / "last"
    if not last.is_symlink():
        return done
    newest = int(os.readlink(last).rstrip("/").split("/")[-1])  # lerobot points `last` at a finished checkpoint
    for d in sorted((p for p in local.glob("[0-9]*") if p.name.isdigit()), key=lambda p: int(p.name)):
        step = int(d.name)
        if step > newest or d.name in done:
            continue
        dst = drive / d.name
        if not (dst / COMPLETE).exists():
            n = _copy_tree(d / "pretrained_model", dst / "pretrained_model")
            (dst / COMPLETE).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            log(f"checkpoint {step}: pretrained_model ({n} files) -> {dst}")
        if step == newest and (d / "training_state").exists() and not (dst / "training_state" / COMPLETE).exists():
            _copy_tree(d / "training_state", dst / "training_state")
            (dst / "training_state" / COMPLETE).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            for old in drive.glob("[0-9]*"):
                if old.name != d.name and (old / "training_state").exists():
                    shutil.rmtree(old / "training_state", ignore_errors=True)
            log(f"checkpoint {step}: training_state -> {dst} (resumable)")
        if step < newest or (dst / "training_state" / COMPLETE).exists() or not (d / "training_state").exists():
            done.add(d.name)
    return done


def sync_now(run: str) -> None:
    """Manual rescue from any cell (even after a kernel restart): copy checkpoints and metrics to Drive now."""
    sync_checkpoints(run)
    _sync_metric_files(run)
    print(sh(f"ls -la '{DRIVE / 'ckpt' / run}' 2>&1", check=False))


def _run_dir(run: str) -> Path:
    return RUNSTATE / run


def _alive(pid: int | None) -> bool:
    """True while the process exists and is not a zombie (an exited child the kernel has not reaped)."""
    if not pid:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, IndexError, ProcessLookupError):
        return False
    return state not in ("Z", "X")


def _sync_metric_files(run: str) -> None:
    rd = _run_dir(run)
    for src, name in ((rd / "metrics.csv", f"{run}.csv"), (rd / "system.csv", f"system_{run}.csv"),
                      (rd / "console.log", f"{run}.log"), (rd / "watch.log", f"{run}.watch.log")):  # fmt: skip
        if src.exists():
            _copy_file(src, DRIVE / "metrics" / name)


def _sync_trackio_db() -> None:
    """Consistent copy of the live Trackio SQLite files (sqlite backup API), then contents-only copy to Drive."""
    import sqlite3

    if not TRACKIO_LOCAL.exists():
        return
    snap = RUNSTATE / "_trackio_snapshot"
    for f in TRACKIO_LOCAL.rglob("*"):
        if not f.is_file() or f.name.endswith(("-wal", "-shm", "-journal", ".part")):
            continue
        out = snap / f.relative_to(TRACKIO_LOCAL)
        out.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix == ".db":
            src, dst = sqlite3.connect(f), sqlite3.connect(out)
            with dst:
                src.backup(dst)
            src.close()
            dst.close()
        else:
            shutil.copyfile(f, out)
    _copy_tree(snap, DRIVE / "trackio")


def restore_trackio() -> None:
    """Bring the Trackio database back from Drive (other sessions' runs included) before launching."""
    src = DRIVE / "trackio"
    if src.exists() and not TRACKIO_LOCAL.exists():
        _copy_tree(src, TRACKIO_LOCAL)
    TRACKIO_LOCAL.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKIO_DIR"] = str(TRACKIO_LOCAL)


METRIC_FIELDS = ["time", "step", "smpl", "ep", "epch", "loss", "grdn", "lr", "data_s", "prep_s", "updt_s", "step_s",
                 "smp/s", "mem_gb"]  # fmt: skip
SYSTEM_FIELDS = ["time", "gpu_util", "gpu_mem_used_gb", "gpu_mem_total_gb", "gpu_power_w", "gpu_temp_c", "cpu_pct",
                 "ram_used_gb", "ram_total_gb"]  # fmt: skip


def watch(run: str) -> None:
    """Watcher process body (python vptrain.py watch <run>): console log -> metrics CSV, system sampler, and the
    Drive sync of metrics (30 s), checkpoints (60 s) and Trackio (5 min). Ends after the training process."""
    import psutil

    rd = _run_dir(run)
    state = json.loads((rd / "state.json").read_text())
    pid, step, log_freq = state["pid"], state["start_step"], state["log_freq"]
    wlog = open(rd / "watch.log", "a")

    def log(msg: str) -> None:
        wlog.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        wlog.flush()

    def guarded(name: str, fn) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - a sync error must never stop the watcher
            import traceback

            log(f"ERROR in {name}: {e!r}\n{traceback.format_exc()}")

    log(f"watcher start: training pid {pid}, start step {step}, log every {log_freq}")
    mcsv, scsv = rd / "metrics.csv", rd / "system.csv"
    extra_fields: list[str] | None = None
    if mcsv.exists() and mcsv.stat().st_size > 0:
        extra_fields = open(mcsv).readline().strip().split(",")[len(METRIC_FIELDS):]
    if not scsv.exists():
        with open(scsv, "w", newline="") as f:
            csv.writer(f).writerow(SYSTEM_FIELDS)
    offset, partial, done = state.get("console_offset", 0), "", set()
    t_metrics = t_ckpt = t_trackio = 0.0
    while True:
        finished = not _alive(pid)
        # 1) new console lines -> metrics rows (exact step from our counter; lerobot rounds it to K/M)
        try:
            with open(rd / "console.log", "rb") as f:
                f.seek(offset)
                chunk = f.read()
                offset = f.tell()
            text = partial + chunk.decode("utf-8", "replace")
            lines = re.split(r"[\r\n]", text)
            partial = "" if finished else lines.pop()
            rows = []
            for line in lines:
                r = parse_log_line(line)
                if r:
                    step += log_freq
                    rows.append({**r, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step})
            if rows:
                if extra_fields is None:
                    extra_fields = sorted(k for k in rows[0] if k not in METRIC_FIELDS)
                    with open(mcsv, "w", newline="") as f:
                        csv.writer(f).writerow(METRIC_FIELDS + extra_fields)
                with open(mcsv, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=METRIC_FIELDS + extra_fields, extrasaction="ignore")
                    w.writerows(rows)
        except Exception as e:  # noqa: BLE001
            log(f"ERROR in metrics parsing: {e!r}")
        # 2) system sample
        def sample() -> None:  # noqa: E306
            q = sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu "
                   "--format=csv,noheader,nounits", check=False).strip().split(",")  # fmt: skip
            vm = psutil.virtual_memory()
            g = [float(x) for x in q] if len(q) == 5 else [float("nan")] * 5
            with open(scsv, "a", newline="") as f:
                csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), g[0], g[1] / 1024, g[2] / 1024, g[3],
                                        g[4], psutil.cpu_percent(), (vm.total - vm.available) / 1e9, vm.total / 1e9])
        guarded("system sample", sample)
        now = time.time()
        if finished or now - t_metrics > 30:
            guarded("metrics -> Drive", lambda: _sync_metric_files(run))
            t_metrics = now
        if finished or now - t_ckpt > 60:
            guarded("checkpoints -> Drive", lambda: sync_checkpoints(run, done, log))
            t_ckpt = now
        if finished or now - t_trackio > 300:
            guarded("trackio -> Drive", _sync_trackio_db)
            t_trackio = now
        if finished:
            log("training process ended; final sync done")
            guarded("metrics -> Drive", lambda: _sync_metric_files(run))
            return
        time.sleep(10)


_PROCS: dict[str, subprocess.Popen] = {}  # training processes started by this kernel (for the exit code)


class RunHandle:
    """What the notebook holds: reads the files of a detached run. Safe to recreate with attach(run)."""

    def __init__(self, run: str):
        self.run = run
        self.dir = _run_dir(run)
        self.state = json.loads((self.dir / "state.json").read_text())

    def running(self) -> bool:
        return _alive(self.state["pid"])

    def watcher_running(self) -> bool:
        return _alive(self.state.get("watcher_pid"))

    def exit_code(self) -> int | None:
        p = _PROCS.get(self.run)
        return p.poll() if p is not None else None

    def tail(self, n: int = 5) -> str:
        f = self.dir / "console.log"
        if not f.exists():
            return ""
        lines = [x for x in re.split(r"[\r\n]+", f.read_bytes()[-20000:].decode("utf-8", "replace")) if x.strip()]
        return "\n".join(lines[-n:])

    def wait(self, poll_s: int = 30) -> int | None:
        while self.running():
            time.sleep(poll_s)
        p = _PROCS.get(self.run)
        if p is not None:
            p.wait()  # reap the child
        for _ in range(60):  # let the watcher finish its final sync
            if not self.watcher_running():
                break
            time.sleep(10)
        ended_ok = "End of training" in (self.dir / "console.log").read_text(errors="replace")
        print(f"{self.run}: " + ("End of training" if ended_ok else "ended WITHOUT 'End of training' (see the log)"))
        return self.exit_code()

    def status(self) -> None:
        print(f"{self.run}: training {'RUNNING' if self.running() else 'stopped'} (pid {self.state['pid']}), "
              f"watcher {'running' if self.watcher_running() else 'stopped'}")  # fmt: skip
        w = self.dir / "watch.log"
        if w.exists():
            print("watch.log:", *w.read_text().splitlines()[-4:], sep="\n  ")


def attach(run: str) -> RunHandle | None:
    """Handle of a run started earlier in this runtime (e.g. after a kernel restart); restarts its watcher if needed."""
    if not (_run_dir(run) / "state.json").exists():
        return None
    h = RunHandle(run)
    if h.running() and not h.watcher_running():
        _start_watcher(run)
        h = RunHandle(run)
        print(f"{run}: watcher restarted")
    return h


def _start_watcher(run: str) -> int:
    rd = _run_dir(run)
    st = json.loads((rd / "state.json").read_text())
    env = {**os.environ, "VPSORT_DRIVE": str(DRIVE), "VPSORT_OUTPUTS": str(OUTPUTS), "VPSORT_RUNSTATE": str(RUNSTATE),
           "VPSORT_TRACKIO": str(TRACKIO_LOCAL), "VPSORT_LEROBOT_DIR": str(LEROBOT_DIR)}  # fmt: skip
    w = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "watch", run], start_new_session=True,
                         stdout=open(rd / "watcher.out", "a"), stderr=subprocess.STDOUT, env=env)  # fmt: skip
    st["watcher_pid"] = w.pid
    (rd / "state.json").write_text(json.dumps(st, indent=2))
    return w.pid


def launch(spec: RunSpec, p: Plan, data_root: Path, hw: dict, aug_backend: str = "gpu") -> RunHandle:
    existing = attach(spec.name)
    if existing is not None and existing.running():
        print(f"{spec.name} is already running in this runtime (pid {existing.state['pid']}); attached, not restarted")
        return existing
    restore_trackio()
    config = restore_for_resume(spec.name)
    if config is not None:
        cmd, start = resume_cmd(config), int(config.parent.parent.name)
    else:
        if (OUTPUTS / spec.name).exists():
            shutil.rmtree(OUTPUTS / spec.name)  # stale local dir without a resumable checkpoint on Drive
        episodes, _ = read_splits(data_root, spec)
        cmd = build_cmd(spec, data_root, episodes, batch=p.batch, steps=p.steps, lr=p.lr, workers=p.workers,
                        prefetch=p.prefetch, log_freq=p.log_freq, save_freq=p.save_freq, warmup=p.warmup,
                        output_dir=OUTPUTS / spec.name, aug_backend=aug_backend)  # fmt: skip
        start = 0
    rec = {"run": spec.name, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "resume_from_step": start,
           "cmd": cmd, "plan": asdict(p), "hardware": hw, "lerobot_commit": LEROBOT_COMMIT,
           "spec": asdict(spec)}  # fmt: skip
    meta = DRIVE / "metrics" / f"run_{spec.name}.json"
    meta.parent.mkdir(parents=True, exist_ok=True)
    history = json.loads(meta.read_text()) if meta.exists() else []
    meta.write_text(json.dumps([*history, rec], indent=2))

    rd = _run_dir(spec.name)
    rd.mkdir(parents=True, exist_ok=True)
    # continue the Drive copies of this run's metrics/log (an earlier session), then append locally
    for name, local in ((f"{spec.name}.csv", "metrics.csv"), (f"system_{spec.name}.csv", "system.csv"),
                        (f"{spec.name}.log", "console.log"), (f"{spec.name}.watch.log", "watch.log")):  # fmt: skip
        if not (rd / local).exists() and (DRIVE / "metrics" / name).exists():
            _copy_file(DRIVE / "metrics" / name, rd / local)
    console = rd / "console.log"
    with open(console, "a") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
    offset = console.stat().st_size
    env = {**os.environ, "TRACKIO_DIR": str(TRACKIO_LOCAL), "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(cmd, stdout=open(console, "ab"), stderr=subprocess.STDOUT, start_new_session=True,
                            env=env, cwd=str(LEROBOT_DIR))  # fmt: skip
    _PROCS[spec.name] = proc
    (rd / "state.json").write_text(json.dumps({"run": spec.name, "pid": proc.pid, "start_step": start,
                                               "log_freq": p.log_freq, "console_offset": offset,
                                               "started": rec["started"]}, indent=2))  # fmt: skip
    _start_watcher(spec.name)
    print(("RESUME " if start else "START ") + " ".join(cmd[:3]) + f" ...  (pid {proc.pid}, detached)")
    return RunHandle(spec.name)


# ------------------------------------------------------------------------------------------ view
def dashboard(port: int = 7860, height: int = 900) -> None:
    """Trackio dashboard inside the notebook (local database, no public share link)."""
    restore_trackio()
    import trackio
    from google.colab import output

    trackio.show(project=TRACKIO_PROJECT, open_browser=False, block_thread=False, server_port=port)
    output.serve_kernel_port_as_iframe(port, height=height)


def _metric_file(run: str, local_name: str, drive_name: str) -> Path:
    """The watcher's local file when this runtime runs the job (fresh), else the Drive copy (other sessions)."""
    local = _run_dir(run) / local_name
    return local if local.exists() else DRIVE / "metrics" / drive_name


def load_metrics(runs: list[str]):
    import pandas as pd

    frames = {}
    for r in runs:
        f = _metric_file(r, "metrics.csv", f"{r}.csv")
        if f.exists() and f.stat().st_size > 0:
            df = pd.read_csv(f)
            frames[r] = df.drop_duplicates("step", keep="last") if "step" in df else df  # resumed steps re-logged
    return frames


def live_plot(runs: list[str], refresh_s: int = 30, minutes: float | None = None, session: RunHandle | None = None):
    """Matplotlib view of the metrics CSVs; stops when `session` ends or after `minutes`. Interrupting this cell
    never stops training."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from IPython.display import clear_output

    t_end = time.time() + 60 * minutes if minutes else None
    while True:
        m = load_metrics(runs)
        sys_f = [_metric_file(r, "system.csv", f"system_{r}.csv") for r in runs]
        sysdf = pd.concat([pd.read_csv(f) for f in sys_f if f.exists() and f.stat().st_size > 0] or [pd.DataFrame()])
        clear_output(wait=True)
        fig, ax = plt.subplots(2, 4, figsize=(20, 8))
        for name, df in m.items():
            for a, col in zip(ax[0], ["loss", "grdn", "lr", "smp/s"], strict=True):
                if col in df:
                    a.plot(df["step"], df[col], label=name)
                    a.set_title(col)
            if "data_s" in df:
                ax[1][0].plot(df["step"], df["data_s"], label=f"{name} data_s")
                ax[1][0].plot(df["step"], df["updt_s"], "--", label=f"{name} updt_s")
            if "mem_gb" in df:
                ax[1][1].plot(df["step"], df["mem_gb"], label=name)
        ax[0][0].set_yscale("log")
        ax[1][0].set_title("data_s vs updt_s (s)")
        ax[1][1].set_title("peak allocated VRAM (GB)")
        if len(sysdf):
            ax[1][2].plot(sysdf["gpu_util"].values, label="GPU %")
            ax[1][2].plot(sysdf["cpu_pct"].values, label="CPU %")
            ax[1][2].set_title("utilisation (10 s samples)")
            ax[1][3].plot(sysdf["gpu_mem_used_gb"].values, label="VRAM used")
            ax[1][3].plot(sysdf["ram_used_gb"].values, label="RAM used")
            ax[1][3].set_title("memory (GB)")
        for a in ax.flat:
            if a.lines:
                a.legend(fontsize=7)
        plt.tight_layout()
        plt.show()
        for name, df in m.items():
            last = df.iloc[-1]
            print(f"{name}: step {int(last['step'])}  loss {last['loss']:.4f}  {last.get('smp/s', float('nan')):.0f} smp/s"
                  f"  epoch {last.get('epch', float('nan')):.2f}")  # fmt: skip
        if session is not None:
            session.status()
            print(session.tail(3))
            if not session.running():
                print("training process ended")
                return
        if t_end and time.time() > t_end:
            return
        time.sleep(refresh_s)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "watch":
        watch(sys.argv[2])
    else:
        raise SystemExit("usage: python vptrain.py watch <run>")
