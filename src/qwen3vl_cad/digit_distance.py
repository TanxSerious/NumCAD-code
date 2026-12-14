"""Interval digit-distance loss for fixed-format ``d.dddd`` CAD literals (numeric SFT plan A).

Qwen's tokenizer writes every digit and the decimal point as separate tokens, so a
literal ``0.2969`` is the label span ``0 . 2 9 6 9``. Under teacher forcing, choosing
digit ``d`` at place ``k`` (0 = units, 4 = 4th decimal) after the ground-truth prefix
restricts the final magnitude to the interval of 4-decimal values with that prefix.
Its cost is the distance from the ground-truth magnitude to that interval, so a
near-miss across a carry (0.3 for 0.2969) is cheap and a distant digit is expensive.
The sign token (``(-``, ``,-``) is not supervised here; plain CE still covers it.
"""

from __future__ import annotations

import torch

DIGIT_TOKENS = tuple(str(value) for value in range(10))
PLACE_UNITS = (10000, 1000, 100, 10, 1)  # value of one step at place k, in units of 1e-4
SPAN_OFFSETS = (0, 2, 3, 4, 5)  # token offsets of the five digits within "d.dddd"


def find_literals(
    labels: torch.Tensor, digit_lookup: torch.Tensor, dot_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Locate every ``d.dddd`` literal in ``labels`` (B, L; -100 = unsupervised).

    Returns (row, positions, digits): row (N,), positions (N, 5) token indices of the
    five digits, digits (N, 5) their values. Integers with two digits or literals with
    more than four decimals do not match and are left to CE alone.
    """
    batch, length = labels.shape
    digit = torch.full_like(labels, -1)
    supervised = labels >= 0
    digit[supervised] = digit_lookup[labels[supervised]]
    dot = labels == dot_id
    is_digit = torch.nn.functional.pad(digit >= 0, (1, 6), value=False)
    is_dot = torch.nn.functional.pad(dot, (1, 6), value=False)
    start = (
        is_digit[:, 1 : length + 1]
        & is_dot[:, 2 : length + 2]
        & is_digit[:, 3 : length + 3]
        & is_digit[:, 4 : length + 4]
        & is_digit[:, 5 : length + 5]
        & is_digit[:, 6 : length + 6]
        & ~is_digit[:, 7 : length + 7]
        & ~is_digit[:, 0:length]
        & ~is_dot[:, 0:length]
    )
    row, index = start.nonzero(as_tuple=True)
    offsets = torch.tensor(SPAN_OFFSETS, device=labels.device)
    positions = index[:, None] + offsets
    return row, positions, digit[row[:, None], positions]


def interval_costs(digits: torch.Tensor, cap: float) -> torch.Tensor:
    """Distance from each literal's magnitude to the interval reachable after digit d.

    digits (N, 5) -> costs (N, 5, 10) in value units, capped at ``cap``. The ground-truth
    digit always costs 0.
    """
    units = torch.tensor(PLACE_UNITS, device=digits.device)
    scaled = digits * units
    value = scaled.sum(-1)[:, None, None]
    prefix = (scaled.cumsum(-1) - scaled)[..., None]
    candidates = torch.arange(10, device=digits.device)
    low = prefix + candidates * units[:, None]
    high = low + units[:, None] - 1
    gap = torch.maximum(low - value, value - high).clamp(min=0)
    return (gap.float() * 1e-4).clamp(max=cap)


def digit_distance(
    logits: torch.Tensor,
    labels: torch.Tensor,
    digit_ids: torch.Tensor,
    digit_lookup: torch.Tensor,
    dot_id: int,
    cap: float,
) -> dict[str, torch.Tensor]:
    """Expected interval cost over all literal digits, with softmax over digit tokens only.

    Logits at position t predict labels[t + 1]. Returns the differentiable ``total``
    (sum over digit positions) plus detached diagnostics.
    """
    shift_logits = logits[:, :-1]
    shift_labels = labels[:, 1:]
    row, positions, digits = find_literals(shift_labels, digit_lookup, dot_id)
    if row.numel() == 0:
        zero = logits.sum() * 0.0
        return {"total": zero, "cost": zero.detach(), "digits": digits, "row": row,
                "positions": positions, "literals": row.new_zeros(())}
    digit_logits = shift_logits[row[:, None, None], positions[:, :, None], digit_ids].float()
    probs = digit_logits.softmax(-1)
    cost = interval_costs(digits, cap)
    expected = (probs * cost).sum(-1)
    return {
        "total": expected.sum(),
        "probs": probs.detach(),
        "cost": cost,
        "expected": expected.detach(),
        "digits": digits,
        "row": row,
        "positions": positions,
        "literals": row.new_tensor(row.numel()),
    }


@torch.no_grad()
def place_stats(logits: torch.Tensor, terms: dict[str, torch.Tensor], digit_ids: torch.Tensor) -> torch.Tensor:
    """Per place k = 0..4: summed expected interval cost and summed full-vocab top-1 hits -> (10,)."""
    if terms["row"].numel() == 0:
        return logits.new_zeros(10, dtype=torch.float32)
    rows = logits[:, :-1][terms["row"][:, None], terms["positions"]]
    hits = rows.argmax(-1) == digit_ids[terms["digits"]]
    return torch.cat([terms["expected"].sum(0), hits.float().sum(0)])


@torch.no_grad()
def logit_gradient_norms(
    logits: torch.Tensor, terms: dict[str, torch.Tensor], digit_ids: torch.Tensor, weight: float,
    chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared logit-gradient norms of per-token CE and of weight * distance at literal digits.

    CE: ||softmax(z) - onehot||^2 over the full vocabulary. Distance (digit softmax p):
    d/dz_j sum_d p_d c_d = p_j (c_j - E_p[c]).
    """
    if terms["row"].numel() == 0:
        zero = logits.new_zeros((), dtype=torch.float32)
        return zero, zero
    rows = logits[:, :-1][terms["row"][:, None], terms["positions"]].reshape(-1, logits.shape[-1])
    target = digit_ids[terms["digits"].reshape(-1)]
    ce_sq = logits.new_zeros((), dtype=torch.float32)
    for begin in range(0, rows.shape[0], chunk):
        block = rows[begin : begin + chunk].float()
        lse = block.logsumexp(-1)
        sum_sq = (2.0 * (block - lse[:, None])).exp().sum(-1)
        p_star = (block.gather(1, target[begin : begin + chunk, None]).squeeze(1) - lse).exp()
        ce_sq += (sum_sq - 2.0 * p_star + 1.0).sum()
    grad = weight * terms["probs"] * (terms["cost"] - terms["expected"][..., None])
    return ce_sq, grad.pow(2).sum()
