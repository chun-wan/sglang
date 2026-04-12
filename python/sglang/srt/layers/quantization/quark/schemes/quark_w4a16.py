"""Quark W4A16: INT4 weight-only with Triton fused dequant+GEMM.
Never materializes full FP16 weight — dequants per-tile inside Triton kernel.
"""
from typing import Any, Optional, cast

import torch
import triton
import triton.language as tl
from torch.nn import Parameter

from sglang.srt.layers.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from sglang.srt.layers.quantization.quark.schemes import QuarkLinearScheme

__all__ = ["QuarkW4A16"]


@triton.jit
def _int4_dequant_gemm_kernel(
    X_ptr, W_ptr, S_ptr, Z_ptr, Out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wk, stride_wn_packed,
    stride_sg, stride_sn,
    stride_zg, stride_zn_packed,
    stride_om, stride_on,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    w_col = offs_n // 8
    w_bit = offs_n % 8

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        x_ptrs = X_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        mask_x = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        x = tl.load(x_ptrs, mask=mask_x, other=0.0).to(tl.float32)

        group_idx = k_start // GROUP_SIZE
        mask_n = offs_n < N

        s_ptrs = S_ptr + group_idx * stride_sg + offs_n * stride_sn
        scales = tl.load(s_ptrs, mask=mask_n, other=1.0).to(tl.float32)

        z_col = offs_n // 8
        z_bit = offs_n % 8
        z_ptrs = Z_ptr + group_idx * stride_zg + z_col * stride_zn_packed
        z_packed = tl.load(z_ptrs, mask=mask_n, other=0)
        zeros = ((z_packed >> (z_bit * 4)) & 0xF).to(tl.float32)

        w_ptrs = W_ptr + offs_k[:, None] * stride_wk + w_col[None, :] * stride_wn_packed
        mask_w = (offs_k[:, None] < K) & (w_col[None, :] < (N + 7) // 8)
        w_packed = tl.load(w_ptrs, mask=mask_w, other=0)
        w_int4 = ((w_packed >> (w_bit[None, :] * 4)) & 0xF).to(tl.float32)
        w_dequant = (w_int4 - zeros[None, :]) * scales[None, :]

        acc += tl.dot(x, w_dequant)

    out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_out)


def _fused_int4_gemm(x, w_packed, scales, zeros_packed, group_size):
    if x.dim() > 2:
        orig_shape = x.shape
        x = x.reshape(-1, x.shape[-1])
        reshape = True
    else:
        reshape = False

    M, K = x.shape
    N = w_packed.shape[1] * 8
    out = torch.empty(M, N, dtype=x.dtype, device=x.device)

    BLOCK_M = 32
    BLOCK_N = 64
    BLOCK_K = min(group_size, 64)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _int4_dequant_gemm_kernel[grid](
        x, w_packed, scales, zeros_packed, out,
        M, N, K,
        x.stride(0), x.stride(1),
        w_packed.stride(0), w_packed.stride(1),
        scales.stride(0), scales.stride(1),
        zeros_packed.stride(0), zeros_packed.stride(1),
        out.stride(0), out.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )

    if reshape:
        out = out.reshape(*orig_shape[:-1], N)
    return out


class QuarkW4A16(QuarkLinearScheme):

    def __init__(self, weight_config, input_config=None):
        self.group_size = cast(int, weight_config.get("group_size", 128))
        self.out_dtype = torch.get_default_dtype()

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    def create_weights(
        self,
        layer,
        output_partition_sizes,
        input_size_per_partition,
        params_dtype,
        weight_loader,
        **kwargs,
    ):
        output_size = sum(output_partition_sizes)
        pack_factor = 8
        layer.logical_widths = output_partition_sizes

        w = Parameter(
            torch.empty(input_size_per_partition, output_size // pack_factor, dtype=torch.int32),
            requires_grad=False,
        )
        layer.register_parameter("weight", w)

        num_groups = input_size_per_partition // self.group_size
        s = Parameter(
            torch.empty(num_groups, output_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("weight_scale", s)

        z = Parameter(
            torch.empty(num_groups, output_size // pack_factor, dtype=torch.int32),
            requires_grad=False,
        )
        layer.register_parameter("weight_zero_point", z)

        layer._w4a16_group_size = self.group_size

    def process_weights_after_loading(self, layer) -> None:
        pass

    def apply_weights(self, layer, x, bias=None):
        out = _fused_int4_gemm(
            x,
            layer.weight.data,
            layer.weight_scale.data,
            layer.weight_zero_point.data,
            layer._w4a16_group_size,
        )
        if bias is not None:
            out = out + bias
        return out
