# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

# Triton JIT arguments and return values use Triton's JIT-time types.
# ruff: noqa: ANN001, ANN202


@triton.jit
def _bounded_log_decay_kernel(
    decay_ptr: tl.tensor,
    a_log_ptr: tl.tensor,
    dt_bias_ptr: tl.tensor,
    output_ptr: tl.tensor,
    decay_token_stride: tl.tensor,
    numel: tl.tensor,
    lower_bound: tl.tensor,
    heads: tl.constexpr,
    block_size: tl.constexpr,
) -> None:
    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < numel
    token = offsets // heads
    head = offsets % heads
    decay = tl.load(decay_ptr + token * decay_token_stride + head, mask=mask)
    a_log = tl.load(a_log_ptr + head, mask=mask)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask)
    x = decay.to(tl.float32) + dt_bias.to(tl.float32)
    # As FLA's fused gating: F.softplus, linear above its default threshold.
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = -tl.exp(a_log.to(tl.float32)) * softplus
    tl.store(output_ptr + offsets, tl.maximum(log_decay, lower_bound), mask=mask)


def bounded_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
) -> torch.Tensor:
    """`compute_log_decay` with a lower bound, in one kernel instead of one per op.

    Args:
        a_log: [heads] log decay base parameter.
        decay: [tokens, heads] decay logits; tokens may be strided, e.g. when
            `decay` is a slice of a fused projection.
        dt_bias: [heads] decay bias parameter.
        lower_bound: minimum clamped log decay value.

    Returns:
        The float32 log decays, [tokens, heads].

    """
    assert decay.ndim == 2 and decay.stride(1) == 1, (
        f"Expected [tokens, heads] logits with contiguous heads, got "
        f"{decay.shape=} {decay.stride()=}"
    )
    heads = decay.shape[1]
    assert a_log.shape == dt_bias.shape == (heads,), (
        f"Expected [{heads}] decay parameters, got {a_log.shape=} {dt_bias.shape=}"
    )
    output = torch.empty(decay.shape, dtype=torch.float32, device=decay.device)
    if not decay.numel():
        return output
    block_size = 1024
    _bounded_log_decay_kernel[(cdiv(decay.numel(), block_size),)](
        decay,
        a_log,
        dt_bias,
        output,
        decay.stride(0),
        decay.numel(),
        lower_bound,
        heads,
        block_size,
    )
    return output


@triton.jit
def _gates_kernel(
    decay_ptr: tl.tensor,
    beta_logits_ptr: tl.tensor,
    a_log_ptr: tl.tensor,
    dt_bias_ptr: tl.tensor,
    log_decay_ptr: tl.tensor,
    beta_ptr: tl.tensor,
    decay_token_stride: tl.tensor,
    beta_token_stride: tl.tensor,
    lower_bound: tl.tensor,
    heads: tl.constexpr,
    betas: tl.constexpr,
    block_heads: tl.constexpr,
    block_betas: tl.constexpr,
) -> None:
    token = tl.program_id(0)
    head = tl.arange(0, block_heads)
    mask = head < heads
    decay = tl.load(decay_ptr + token * decay_token_stride + head, mask=mask)
    a_log = tl.load(a_log_ptr + head, mask=mask)
    dt_bias = tl.load(dt_bias_ptr + head, mask=mask)
    x = decay.to(tl.float32) + dt_bias.to(tl.float32)
    softplus = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
    log_decay = tl.maximum(-tl.exp(a_log.to(tl.float32)) * softplus, lower_bound)
    tl.store(log_decay_ptr + token * heads + head, log_decay, mask=mask)
    beta = tl.arange(0, block_betas)
    mask = beta < betas
    logits = tl.load(beta_logits_ptr + token * beta_token_stride + beta, mask=mask)
    tl.store(
        beta_ptr + token * betas + beta, tl.sigmoid(logits.to(tl.float32)), mask=mask
    )


def gdp_gates(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    beta_logits: torch.Tensor,
    lower_bound: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The float32 log decays and update strengths of the FLA kernels, in one
    kernel instead of one per op.

    Args:
        a_log: [heads] log decay base parameter.
        decay: [tokens, heads] decay logits; tokens may be strided.
        dt_bias: [heads] decay bias parameter.
        beta_logits: [tokens, heads, num_householder] update logits; tokens may
            be strided.
        lower_bound: optional minimum log decay clamp.

    Returns:
        `-exp(a_log) * softplus(decay + dt_bias)`, clamped to `lower_bound`, and
        `sigmoid(beta_logits)`, both in float32 and contiguous.

    """
    tokens, heads = decay.shape
    flat_logits = beta_logits.flatten(1)
    assert decay.stride(1) == 1 and flat_logits.stride(1) == 1, (
        f"Expected contiguous heads, got {decay.stride()=} {beta_logits.stride()=}"
    )
    log_decay = decay.new_empty(decay.shape, dtype=torch.float32)
    beta = beta_logits.new_empty(beta_logits.shape, dtype=torch.float32)
    if tokens:
        _gates_kernel[(tokens,)](
            decay,
            flat_logits,
            a_log,
            dt_bias,
            log_decay,
            beta,
            decay.stride(0),
            flat_logits.stride(0),
            float("-inf") if lower_bound is None else lower_bound,
            heads,
            flat_logits.shape[1],
            triton.next_power_of_2(heads),
            triton.next_power_of_2(flat_logits.shape[1]),
        )
    return log_decay, beta
