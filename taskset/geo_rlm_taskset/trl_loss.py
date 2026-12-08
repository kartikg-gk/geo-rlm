"""TRL run-1 policy loss for prime-rl (`trainer.loss.type = "custom"`).

FineEnvs GeoGuesser run 1 trained with TRL 1.12 `GRPOTrainer`: loss_type "dapo",
num_iterations 1, beta 0, and vLLM importance-sampling correction off. With one iteration TRL's
old log-probs are the current ones detached, so the PPO ratio is exactly 1 (its clip never
binds: run 1 logged clip_ratio 0.000) and the per-token loss reduces to

    -A * exp(logp - logp.detach())        value -A, gradient -A * d logp

summed over the step's loss tokens and divided by their total count (dapo's token mean).
prime-rl divides a custom rl loss by exactly that count (`trainer/rl/train.py`: rl_scale = the
global number of rl loss tokens), so this function returns the plain sum.

prime-rl's default losses (IPO, IcePop) instead weight tokens by the trainer/inference
probability ratio and mask tokens outside a trust region; this one does neither, as TRL run 1.
The ratio to the inference log-probs is still reported, for monitoring only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class LossOutputs:  # same fields as prime_rl.trainer.rl.loss.LossOutputs (duck-typed by the trainer)
    loss: Any
    metrics: dict[str, Any] = field(default_factory=dict)


def trl_dapo_loss(inputs, **_: Any) -> LossOutputs:
    import torch

    mask = inputs.loss_mask
    logp = inputs.trainer_logprobs[mask]
    adv = inputs.advantages[mask]
    ratio = torch.exp(logp - logp.detach())  # == 1, carries d logp
    per_token = -adv * ratio
    if inputs.loss_weights is not None:
        per_token = per_token * inputs.loss_weights[mask]
    with torch.no_grad():
        log_mismatch = logp.detach() - inputs.inference_logprobs[mask]
        n = max(int(mask.sum()), 1)
        metrics = {"trl/inference_ratio_mean": log_mismatch.exp().sum() / n,
                   "trl/abs_log_mismatch_mean": log_mismatch.abs().sum() / n}
    return LossOutputs(loss=per_token.sum(), metrics=metrics)
