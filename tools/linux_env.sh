#!/usr/bin/env bash
# Optimized exact Linux stack for the Qwen4-35B-A3B EXL3 v2 checkpoint.
# Source before launching qwengine-linux-serve / qwengine-linux-bench.
# All flags preserve the target distribution; unset the QWR_* variables to return to the
# bit-exact default path (QWR_EXL3_V2=1 is still required to load the EXL3 v2 checkpoint).
export QWR_EXL3_V2=1
export QWR_SUP6_SHARED_FUSE=1      # fused shared-expert gate||up+SwiGLU+down (mul1 CB=2)
export QWR_ROUTER_BF16=1           # keep router in checkpoint BF16
export QWR_ROUTER_WIDE=1           # coalesced BF16 router GEMV
export QWR_C14_ROUTER_TOPK_FUSE=1  # router + top-k + shared gate batch kernel
export QWR_SUP12_GDN_NORM_ROT=1    # fused GDN out-norm + rotation
export QWR_SUP2_FLOAT_BATCH=1      # batched F32/BF16 GEMV for GDN ab / router fallbacks
export QWR_MTP=1
export QWR_SPEC_SAMPLED=1
export QWR_MTP_TREE4=1
export QWR_W12_MB_ATTN_GDN_T8=1    # fused GDN verify prologue, required by TREE4
export QWR_W12_MEGAMTP=1           # keep native MTP chain width / wide verify
export QWR_W12_MOON_SHORTHEAD=1
export QWR_DRAFT_VOCAB=${QWR_DRAFT_VOCAB:-65536}
export QWR_MTP_DRAFT_TEMP=${QWR_MTP_DRAFT_TEMP:-0.70}
export QWR_SUP7_TREE4_FAST=1
