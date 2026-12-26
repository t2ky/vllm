# SPDX-License-Identifier: Apache-2.0
"""Fused multi-LoRA kernel for small batches (decode), enabled by VLLM_CUDA_LORA_FUSED=1.

punica launches [zero the buffer, shrink, expand] for every linear layer. With few rows the data read is tiny
and launch overhead plus empty (LoRA, row block) CTAs dominate. ``csrc/turing/lora_fused_sm75.cu`` does both
steps in one launch with tensor cores (mma.m16n8k8, sm_75 and later), and its output is deterministic.

``lora_fused`` is one custom op: it uses the CUDA kernel for up to 128 rows and the unmodified Triton kernels
otherwise. The choice uses only shapes (Python ints), so it is captured in CUDA graphs as is.

The op is always traced and the environment variable is read inside it. Tracing different ops depending on the
variable is a trap: the torch.compile cache key does not include it, so a cached graph would silently keep the
kernel of the previous setting.
"""

import os

import torch

from vllm.lora.ops.triton_ops.lora_expand_op import _lora_expand
from vllm.lora.ops.triton_ops.lora_shrink_op import _lora_shrink
from vllm.turing._ext import load_ext
from vllm.utils.torch_utils import direct_register_custom_op

ENABLED = os.environ.get("VLLM_CUDA_LORA_FUSED", "0") == "1"
MODE = int(os.environ.get("VLLM_CUDA_LORA_FUSED_MODE", "0"))  # 0: one launch, 1: two launches (no spin wait)
STATS = {"cuda": 0, "triton": 0}


def warm(device) -> None:
    """Allocate the scratch buffer before any CUDA graph is captured."""
    if not ENABLED:
        return
    load_ext("cuda_lora_ext").warm(torch.zeros(1, device=device))


def _usable(y, x, a, b) -> bool:
    return (
        ENABLED
        and x.dtype == torch.float16
        and y.dtype == torch.float16
        and a[0].dtype == torch.float16
        and all(w.size(-2) % 32 == 0 for w in b)
        and y.stride(0) % 8 == 0
        and load_ext("cuda_lora_ext").can_run(x.size(0), x.size(1), b[0].size(-1), len(b))
    )


@torch.inference_mode()
def _lora_fused(
    output_tensor: torch.Tensor,  # [num_tokens, sum(output_slices)]
    inputs: torch.Tensor,  # [num_tokens, hidden_size]
    lora_a_weights: list[torch.Tensor],
    lora_b_weights: list[torch.Tensor],
    token_lora_mapping: torch.Tensor,
    token_indices_sorted_by_lora_ids: torch.Tensor,
    num_tokens_per_lora: torch.Tensor,
    lora_token_start_loc: torch.Tensor,
    lora_ids: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    num_active_loras: torch.Tensor,
    scaling: float,
) -> None:
    if no_lora_flag_cpu.item():
        return
    if _usable(output_tensor, inputs, lora_a_weights, lora_b_weights):
        STATS["cuda"] += 1
        load_ext("cuda_lora_ext").run(
            output_tensor, inputs.contiguous(), list(lora_a_weights), list(lora_b_weights),
            token_indices_sorted_by_lora_ids, num_tokens_per_lora, lora_token_start_loc, lora_ids,
            scale=scaling, mode=MODE,
        )
        return
    STATS["triton"] += 1
    meta = (token_lora_mapping, token_indices_sorted_by_lora_ids, num_tokens_per_lora, lora_token_start_loc,
            lora_ids, no_lora_flag_cpu, num_active_loras)
    buf = torch.empty((len(lora_b_weights), inputs.size(0), lora_b_weights[0].size(-1)), dtype=torch.float32,
                      device=inputs.device)
    _lora_shrink(inputs, lora_a_weights, buf, *meta, scaling)
    _lora_expand(buf, lora_b_weights, output_tensor, *meta, offset_start=0, add_inputs=True)


direct_register_custom_op(op_name="lora_fused", op_func=_lora_fused, mutates_args=["output_tensor"])
lora_fused = torch.ops.vllm.lora_fused
