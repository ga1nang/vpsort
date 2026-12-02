"""Phase 0: report the dtype of SmolVLA's trainable parameters (bf16 update-erasure check).

Usage: uv run --no-sync python vpsort/tools/check_smolvla_dtype.py [--path lerobot/smolvla_base]
Loads on CPU; prints dtype sets for trainable / frozen parameters and the expert's dtype.
"""

import argparse
from collections import Counter

import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="lerobot/smolvla_base")
    args = ap.parse_args()

    policy = SmolVLAPolicy.from_pretrained(args.path)
    policy.to("cpu")
    cfg = policy.config
    print("config: train_expert_only", cfg.train_expert_only, "| freeze_vision_encoder", cfg.freeze_vision_encoder,
          "| dtype", cfg.dtype, "| use_amp", cfg.use_amp, "| chunk_size", cfg.chunk_size,
          "| n_action_steps", cfg.n_action_steps, "| empty_cameras", cfg.empty_cameras)

    trainable = Counter(p.dtype for p in policy.parameters() if p.requires_grad)
    frozen = Counter(p.dtype for p in policy.parameters() if not p.requires_grad)
    n_tr = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print("trainable dtypes:", dict(trainable), f"({n_tr / 1e6:.1f} M params)")
    print("frozen dtypes:", dict(frozen))
    expert = policy.model.vlm_with_expert.lm_expert
    print("action expert dtypes:", dict(Counter(p.dtype for p in expert.parameters())))
    verdict = "BF16 PRESENT -> fp32 fix needed" if torch.bfloat16 in trainable else "trainable params are not bf16"
    print("VERDICT:", verdict)


if __name__ == "__main__":
    main()
