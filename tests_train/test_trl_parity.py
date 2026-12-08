"""The policy update equals TRL run 1's (FineEnvs GeoGuesser): same advantages, same masking,
same token-mean, same gradient. Needs torch (+ prime-rl's trainer package for the real
`compute_loss`); runs in the dev container (train/trl_parity_check.sh), skipped elsewhere."""

import math

import pytest

torch = pytest.importorskip("torch")


def trl_reference(logits, ids, model_mask, rewards, truncated, group):
    """TRL 1.12 GRPOTrainer, run-1 settings: scale_rewards="group", loss_type="dapo",
    num_iterations=1 (old logps = current, detached), beta=0, IS correction off,
    mask_truncated_completions=True, epsilon 0.2 (inert). Written from trl/trainer/grpo_trainer.py."""
    r = torch.tensor(rewards)
    g = r.view(-1, group)
    mean = g.mean(1).repeat_interleave(group)
    std = g.std(1).repeat_interleave(group)  # unbiased, as trl nanstd
    adv = ((r - mean) / (std + 1e-4)).unsqueeze(1)
    logp = torch.log_softmax(logits, -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    old = logp.detach()
    coef1 = torch.exp(logp - old)
    coef2 = torch.clamp(coef1, 1 - 0.2, 1 + 0.2)
    per_token = -torch.min(coef1 * adv, coef2 * adv)
    mask = model_mask * (~torch.tensor(truncated)).unsqueeze(1)
    return (per_token * mask).sum() / mask.sum().clamp(min=1.0)


def ours(logits, ids, model_mask, rewards, truncated, group):
    """Our pipeline: patched prime-rl GRPO advantages (scale_by_group_std, mask_truncated,
    keep_zero_advantage), prime-rl's zero-advantage pruning, its compute_loss with rl_scale = the
    global rl token count, and our custom loss."""
    from geo_rlm_taskset.trl_loss import trl_dapo_loss

    KEEP = 1e-30  # prime_rl.orchestrator.algo.grpo.KEEP_ZERO_ADVANTAGE
    advs = []
    for k in range(0, len(rewards), group):
        g = torch.tensor(rewards[k:k + group])
        scale = 1.0 / (g.std().item() + 1e-4)
        for j, rew in enumerate(g.tolist()):
            a = (rew - g.mean().item()) * scale
            if truncated[k + j]:
                a = 0.0
            elif a == 0.0:
                a = KEEP
            advs.append(a)
    logp = torch.log_softmax(logits, -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    per_seq_adv = [torch.full_like(logp[i], advs[i], dtype=torch.float32) for i in range(len(advs))]
    # prime-rl transports/payload.py: tokens with advantage exactly 0 leave the rl component
    masks = [(model_mask[i].bool() & (per_seq_adv[i] != 0.0)) for i in range(len(advs))]
    n_rl = sum(int(m.sum()) for m in masks) or 1
    try:
        from prime_rl.trainer.rl.loss import CustomLoss, compute_loss
        from prime_rl.configs.components.trainer.loss import CustomLossConfig

        loss_obj = CustomLoss(CustomLossConfig(import_path="geo_rlm_taskset.trl_loss.trl_dapo_loss"))
        loss, _ = compute_loss(
            trainer_logprobs=[logp[i] for i in range(len(advs))],
            inference_logprobs=[logp[i].detach() - 0.01 for i in range(len(advs))],
            ref_logprobs=None, advantages=per_seq_adv, loss_mask=masks, rl_weights=None, ce_weights=None,
            ref_kl_weights=None, rl_loss_fn=loss_obj, rl_scale=float(n_rl), ce_scale=1.0, ref_kl_scale=1.0)
        return loss, "prime_rl.compute_loss"
    except ImportError:
        from types import SimpleNamespace
        total = sum(trl_dapo_loss(SimpleNamespace(
            trainer_logprobs=logp[i], inference_logprobs=logp[i].detach(), advantages=per_seq_adv[i],
            loss_mask=masks[i], loss_weights=None)).loss for i in range(len(advs)))
        return total / n_rl, "replica"


CASES = {
    "spread + truncated + tool tokens": ([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.6, 0.4], [False, True] + [False] * 6),
    "one rollout exactly at the mean": ([0.2, 0.4, 0.6, 0.4, 0.4, 0.4, 0.4, 0.4], [False] * 8),
}


@pytest.mark.parametrize("name", list(CASES))
def test_gradient_equals_trl_run1(name):
    rewards, truncated = CASES[name]
    torch.manual_seed(0)
    b, t, v = 8, 12, 50
    base = torch.randn(b, t, v, dtype=torch.float64)
    ids = torch.randint(0, v, (b, t))
    model_mask = (torch.rand(b, t) > 0.3).double()  # 0 = tool result / prompt tokens
    grads = []
    for fn in (trl_reference, ours):
        logits = base.clone().requires_grad_(True)
        out = fn(logits, ids, model_mask, rewards, truncated, 8)
        loss = out[0] if isinstance(out, tuple) else out
        loss.backward()
        grads.append(logits.grad)
        if isinstance(out, tuple):
            print("our path:", out[1])
    # equal up to float32 rounding of the advantages (TRL: float32 tensors; prime-rl: Python floats)
    scale = grads[0].abs().max()
    assert (grads[0] - grads[1]).abs().max() <= 1e-6 * scale, (grads[0] - grads[1]).abs().max() / scale
    assert grads[0].abs().sum() > 0


def test_dead_group_still_steps_with_zero_gradient():
    """All rollouts equal: TRL takes a zero-gradient step (Adam momentum still applies);
    ours keeps the tokens (advantage 1e-30) so the step happens, with gradient ~0."""
    torch.manual_seed(1)
    base = torch.randn(8, 6, 20, dtype=torch.float64)
    ids = torch.randint(0, 20, (8, 6))
    mask = torch.ones(8, 6, dtype=torch.float64)
    logits = base.clone().requires_grad_(True)
    loss, _ = ours(logits, ids, mask, [0.5] * 8, [False] * 8, 8)
    loss.backward()
    assert logits.grad.abs().max() < 1e-28 and math.isfinite(float(loss))
