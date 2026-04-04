# FA4 + KVTC ROCm Experimental Results

## Hardware: 8x MI325X (gfx942), ROCm 7.2, PyTorch 2.9.1

## FA4 CK Attention Kernel Benchmarks

### Kernel-level (standalone, b2 s2048 h32 d128 BF16)

| Backend | Avg TFLOPS |
|---|---|
| CK v3 ASM (FA4) | 410.1 |
| CK AVO-optimized | 343.8 |
| aiter FA2 (CK tile) | 314.9 |
| Triton AVO R20 | 243.2 |
| PyTorch SDPA | 220.3 |
| Triton v1 | 162.2 |

### Kimi K2.5 W4A8 E2E Serving (con=40, input=10240, output=512)

| Attention Backend | Mean TPOT (ms) | Output tok/s | Mean TTFT (ms) |
|---|---|---|---|
| CK v3 ASM (aiter) | 58.43 | 531 | 3383 |
| Triton | 73.60 | 423 | 4523 |
| **Improvement** | **-20.6%** | **+25.6%** | **-25.2%** |

Note: CK v3 ASM loads `fmha_v3_fwd/MI300/fwd_hd192x128_bf16_causal_rtna_group.co`

## KVTC KV Cache Compression (MLA, kv_dim=576)

| Bits | Compression | Mean Error | Memory (batch=40, seq=10K) |
|---|---|---|---|
| 4-bit | 2x | 0.129 | 30 GB → 15 GB |
| 8-bit | 2x | 0.008 | 30 GB → 15 GB |

## FlyDSL MFMA Flash Attention

| Feature | Status |
|---|---|
| MFMA Q@K^T (8 steps) | CORRECT (max_err=0.002) |
| LDS softmax reduction | CORRECT |
| MFMA P@V (8 steps) | CORRECT |
| ISA: 1934 lines | AVO 20 rounds optimized |
| Key finding | operands must be vector<4xi16> |

## Environment Variables

```bash
# Enable KVTC compression
export KVTC_ENABLED=1
export KVTC_TARGET_BITS=4  # 2, 4, or 8

# FA4 CK attention (default with aiter)
# --attention-backend aiter  (auto-dispatches to CK v3 ASM)
```
