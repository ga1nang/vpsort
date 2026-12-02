"""Tests for the Colab training helper (no GPU, no Colab).  Run:
../.venv/bin/python -m pytest vpsort/tests -c vpsort/pytest.ini
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import draccus
import pytest

VPSORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VPSORT / "colab"))

import vptrain as vt  # noqa: E402

HW = {"gpu": "NVIDIA L4", "vram_gb": 23.7, "bf16": True, "cpus": 12, "ram_total_gb": 53.0, "ram_free_gb": 48.0}


def real_metrics_line(step: int = 2500) -> str:
    """A metrics line produced by lerobot's own MetricsTracker, with the meters lerobot-train declares."""
    from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

    meters = {
        "loss": AverageMeter("loss", ":.3f", reduction="mean"),
        "grad_norm": AverageMeter("grdn", ":.3f"),
        "lr": AverageMeter("lr", ":0.1e"),
        "dataloading_s": AverageMeter("data_s", ":.3f", reduction="max"),
        "preprocessing_s": AverageMeter("prep_s", ":.3f", reduction="max"),
        "update_s": AverageMeter("updt_s", ":.3f", reduction="max"),
        "step_s": AverageMeter("step_s", ":.3f", reduction="max"),
        "samples_per_s": AverageMeter("smp/s", ":.0f"),
        "gpu_mem_gb": AverageMeter("mem_gb", ":.2f", reduction="max"),
    }
    t = MetricsTracker(64, 128_000, 360, meters, initial_step=step)
    t.loss, t.grad_norm, t.lr = 0.4567, 12.5, 2.83e-05
    t.dataloading_s, t.preprocessing_s, t.update_s, t.step_s, t.samples_per_s, t.gpu_mem_gb = (
        0.012, 0.003, 0.101, 0.118, 542.0, 17.25)
    t.update_metrics({"l1_loss": 0.33, "kld_loss": 0.021})
    return f"INFO 2026-11-30 12:00:00 ot_train.py:928 {t}"


def test_parse_real_metrics_line():
    row = vt.parse_log_line(real_metrics_line())
    assert row is not None
    assert row["loss"] == pytest.approx(0.457, abs=1e-3)
    assert row["grdn"] == pytest.approx(12.5)
    assert row["lr"] == pytest.approx(2.8e-05)
    assert row["data_s"] == pytest.approx(0.012) and row["updt_s"] == pytest.approx(0.101)
    assert row["smp/s"] == pytest.approx(542) and row["mem_gb"] == pytest.approx(17.25)
    assert row["step"] == pytest.approx(2000, rel=0.3)  # rounded to K by lerobot; the session counts exactly


def test_parse_ignores_other_lines():
    assert vt.parse_log_line("INFO cfg.steps=12000 (12K)") is None
    assert vt.parse_log_line("Loading weights: 100%|████| 489/489") is None
    assert vt.is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")
    assert not vt.is_oom("step:1 smpl:8 loss:0.1")


def test_fit_batch():
    batch, a, b = vt.fit_batch([(8, 2.0), (32, 5.0)], vram_gb=24.0)
    assert (a, b) == (pytest.approx(1.0), pytest.approx(0.125))
    assert batch == 152 and batch % 8 == 0  # (0.85*24 - 1) / 0.125 = 155.2
    assert vt.fit_batch([(8, 30.0), (16, 31.0)], vram_gb=24.0)[0] == 8  # never below one multiple


def test_scaled_lr_and_prefetch():
    assert vt.scaled_lr(1e-5, 8, 128) == pytest.approx(4e-5)
    assert vt.scaled_lr(1e-5, 8, 512) == pytest.approx(4e-5)  # capped at 4x
    assert vt.scaled_lr(2e-5, 320, 80) == pytest.approx(1e-5)  # smaller batch -> smaller lr
    p = vt.choose_prefetch(48.0, 11, 128, 2)
    assert 2 <= p <= 8
    assert 11 * p * 128 * 2 * vt.FRAME_BYTES / 1e9 <= 0.5 * 48.0 or p == 2
    assert vt.choose_prefetch(4.0, 11, 256, 4) == 2  # tiny RAM -> floor


def test_workers_fit_host_ram():
    assert vt.choose_workers(12) == 11
    assert vt.choose_workers(12, 80.0, 64, 4) == 11  # small batch: all CPUs
    w = vt.choose_workers(12, 80.0, 592, 4)  # diffusion at 592 on an A100 VM was SIGKILLed with 11 workers
    assert 2 <= w < 11
    assert w * (2 * 592 * 4 * vt.FRAME_BYTES / 1e9 + vt.WORKER_RAM_GB) <= 0.5 * 80.0
    assert vt.is_oom("RuntimeError: DataLoader worker (pid 123) is killed by signal: Killed.")


def test_make_plan_steps_lr_budget():
    spec = vt.RUNS["act_white_vp"]
    p = vt.make_plan(spec, 128, "cap", frames=64_000, smp_s=500.0, hw=HW)
    assert p.steps == math.ceil(25 * 64_000 / 128) and not p.time_limited
    assert p.lr == pytest.approx(4e-5) and p.warmup is None and p.save_freq == math.ceil(p.steps / 4)
    assert p.est_hours == pytest.approx(p.steps * 128 / 500 / 3600)
    short = vt.make_plan(spec, 128, "cap", frames=64_000, smp_s=500.0, hw=HW, time_budget_h=0.5)
    assert short.time_limited and short.steps == int(0.5 * 3600 * 500 / 128)
    sv = vt.make_plan(vt.RUNS["smolvla_vp"], 256, "cap", frames=128_000, smp_s=150.0, hw=HW, cu_per_hour=9.6)
    assert sv.warmup == max(100, round(0.05 * sv.steps)) and sv.est_cu == pytest.approx(sv.est_hours * 9.6)


def _policy_overrides(cmd: list[str]) -> list[str]:
    return [a.replace("--policy.", "--", 1) for a in cmd
            if a.startswith("--policy.") and not a.startswith(("--policy.path", "--policy.type", "--policy.device",
                                                               "--policy.push_to_hub"))]  # fmt: skip


CONFIG_CLASS = {
    "act": ("lerobot.policies.act.configuration_act", "ACTConfig"),
    "diffusion": ("lerobot.policies.diffusion.configuration_diffusion", "DiffusionConfig"),
    "multi_task_dit": ("lerobot.policies.multi_task_dit.configuration_multi_task_dit", "MultiTaskDiTConfig"),
    "smolvla": ("lerobot.policies.smolvla.configuration_smolvla", "SmolVLAConfig"),
}


@pytest.mark.parametrize("run", list(vt.RUNS))
def test_build_cmd_flags_parse_into_policy_config(run, tmp_path):
    import importlib

    spec = vt.RUNS[run]
    episodes = None if spec.split == "all" else [0, 2, 5]
    cmd = vt.build_cmd(spec, tmp_path, episodes, batch=64, steps=1000, lr=3e-5, workers=11, prefetch=4,
                       log_freq=50, save_freq=250, warmup=100, output_dir=tmp_path / "out")  # fmt: skip
    assert cmd[0] == "lerobot-train"
    for flag in ("--policy.push_to_hub=false", "--accelerator.mixed_precision=bf16", "--batch_size=64",
                 "--steps=1000", "--num_workers=11", "--prefetch_factor=4", "--trackio.enable=true",
                 f"--trackio.run_name={run}", f"--dataset.repo_id=local/{spec.dataset}",
                 "--dataset.image_transforms.enable=true", "--dataset.image_transforms.backend=gpu"):
        assert flag in cmd, flag
    assert ("--dataset.episodes=[0,2,5]" in cmd) == (episodes is not None)
    for f in spec.lr_flags:
        assert f"{f}=3.000e-05" in cmd
    # every --policy.* override must be a valid field/value of the policy's config class
    ptype = "smolvla" if spec.scheduler == "smolvla" else next(a.split("=")[1] for a in cmd if a.startswith("--policy.type"))
    mod, cls = CONFIG_CLASS[ptype]
    config_cls = getattr(importlib.import_module(mod), cls)
    cfg = draccus.parse(config_cls, args=_policy_overrides(cmd))
    assert cfg.optimizer_lr == pytest.approx(3e-5)
    if ptype == "smolvla":
        assert (cfg.scheduler_warmup_steps, cfg.scheduler_decay_steps) == (100, 1000)
        rename = json.loads(next(a for a in cmd if a.startswith("--rename_map=")).split("=", 1)[1])
        assert rename == {"observation.images.scene": "observation.images.camera1",
                          "observation.images.wrist": "observation.images.camera2"}  # fmt: skip
    if ptype == "diffusion":
        assert tuple(cfg.resize_shape) == (240, 320)
    if ptype == "multi_task_dit":
        assert tuple(cfg.image_resize_shape) == (240, 240) and tuple(cfg.image_crop_shape) == (224, 224)
    # the top-level flags exist in TrainPipelineConfig
    from dataclasses import fields

    from lerobot.configs.train import TrainPipelineConfig

    names = {f.name for f in fields(TrainPipelineConfig)}
    for a in cmd[1:]:
        key = a.split("=", 1)[0].lstrip("-").split(".")[0]
        assert key in names, key


def test_read_splits(tmp_path):
    meta = tmp_path / "vp_marked_360" / "meta"
    meta.mkdir(parents=True)
    (meta / "vpsort_splits.json").write_text(json.dumps({
        "all": {"episodes": [0, 1, 2], "n": 3, "frames": 900},
        "white": {"episodes": [0, 2], "n": 2, "frames": 600},
        "black": {"episodes": [1], "n": 1, "frames": 300}}))  # fmt: skip
    assert vt.read_splits(tmp_path, vt.RUNS["act_white_vp"]) == ([0, 2], 600)
    assert vt.read_splits(tmp_path, vt.RUNS["smolvla_vp"]) == (None, 900)


def test_restore_for_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(vt, "DRIVE", tmp_path / "drive")
    monkeypatch.setattr(vt, "OUTPUTS", tmp_path / "outputs")
    base = tmp_path / "drive" / "ckpt" / "act_mono"
    for step, full in (("001000", False), ("002000", True)):
        (base / step / "pretrained_model").mkdir(parents=True)
        (base / step / "pretrained_model" / "train_config.json").write_text("{}")
        if full:
            (base / step / "training_state").mkdir()
            (base / step / "training_state" / "training_step.json").write_text('{"step": 2000}')
    (base / "003000" / "training_state").mkdir(parents=True)  # half-copied: no training_step.json, no marker
    (base / "003000" / "pretrained_model").mkdir()
    (base / "003000" / "pretrained_model" / "train_config.json").write_text("{}")
    assert vt.latest_drive_checkpoint("act_mono").name == "002000"
    cfg = vt.restore_for_resume("act_mono")
    assert cfg == tmp_path / "outputs" / "act_mono" / "checkpoints" / "002000" / "pretrained_model" / "train_config.json"
    last = tmp_path / "outputs" / "act_mono" / "checkpoints" / "last"
    assert last.is_symlink() and last.resolve().name == "002000"
    assert vt.restore_for_resume("nothing_here") is None


def test_notebooks_are_generated_for_every_run(tmp_path, monkeypatch):
    import make_notebooks as mn

    monkeypatch.setattr(mn, "HERE", tmp_path)
    mn.main()
    for run in vt.RUNS:
        nb = json.loads((tmp_path / f"train_{run}.ipynb").read_text())
        src = "".join("".join(c["source"]) for c in nb["cells"])
        assert f'RUN = "{run}"' in src and "vt.launch(" in src and "vt.probe(" in src
        assert nb["metadata"]["accelerator"] == "GPU"


def test_sync_checkpoints_only_finished_and_one_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(vt, "DRIVE", tmp_path / "drive")
    monkeypatch.setattr(vt, "OUTPUTS", tmp_path / "outputs")
    ck = tmp_path / "outputs" / "act_mono" / "checkpoints"

    def make(step: str) -> None:
        for sub, f in (("pretrained_model", "model.safetensors"), ("training_state", "training_step.json")):
            (ck / step / sub).mkdir(parents=True)
            (ck / step / sub / f).write_text(step)
        (ck / step / "pretrained_model" / "train_config.json").write_text("{}")

    make("000010")
    make("000020")  # being written: `last` still points at 10
    (ck / "last").symlink_to("000010")
    done = vt.sync_checkpoints("act_mono", log=lambda m: None)
    drive = tmp_path / "drive" / "ckpt" / "act_mono"
    assert sorted(p.name for p in drive.iterdir()) == ["000010"]
    assert (drive / "000010" / vt.COMPLETE).exists() and (drive / "000010" / "training_state" / vt.COMPLETE).exists()
    (ck / "last").unlink()
    (ck / "last").symlink_to("000020")
    vt.sync_checkpoints("act_mono", done, log=lambda m: None)
    assert (drive / "000020" / "training_state" / "training_step.json").read_text() == "000020"
    assert not (drive / "000010" / "training_state").exists()  # only the newest stays resumable
    assert (drive / "000010" / "pretrained_model" / "model.safetensors").exists()
    assert vt.latest_drive_checkpoint("act_mono").name == "000020"
    assert not list(drive.rglob("*.part"))


def test_alive():
    import os

    assert vt._alive(os.getpid())
    assert not vt._alive(None) and not vt._alive(2**22 + 12345)
