#!/usr/bin/env bash
# Optimized exact Linux stack for the Qwen4-35B-A3B EXL3 v2 checkpoint.
# Source before launching qwengine-linux-serve / qwengine-linux-bench.
# All flags are numerically verified exact; unset the QWR_* variables to return to the
# bit-exact default path (QWR_EXL3_V2=1 is still required to load the EXL3 v2 checkpoint).
export QWR_EXL3_V2=1
export QWR_SUP6_SHARED_FUSE=1      # fused shared-expert gate||up+SwiGLU+down (mul1 CB=2 supported)
export QWR_ROUTER_BF16=1           # keep router in checkpoint BF16 (skips 42 MB F32 expansion)
export QWR_ROUTER_WIDE=1           # wide coalesced BF16 router GEMV
export QWR_C14_ROUTER_TOPK_FUSE=0  # separate wide router+gate+route is faster in current graph stack
export QWR_SUP12_GDN_NORM_ROT=1    # fused GDN out-norm + rotation for exl3_dense_gemv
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
export QWR_QSA_KV_CB2=1          # mul1 5-bit QSA k||v fusion (bit-identical, 2 launches)
export QWR_GDN_QKVZ_PAIR=1       # mul1 5-bit GDN qkv||z pair fusion (bit-identical, 2 launches)
export QWR_C26_SHARED_VERIFY_FUSE=1  # T=4 verify shared+routed MoE horizontal fusion (bit-identical, -3 launches/layer)
export QWR_V2F_DIRECT=1           # direct per-lane trellis word loads in v2f verify (bit-identical)
export QWR_W12_MOON_TREE16=1      # one-pass draft top-20 selector (bit-identical)
export QWR_SUP12_ROT_DEDUP=1      # fuse dedup into rot_up for v2f (bit-identical)
export QWR_SUP12_COMBINE_64=1     # 1-warp combine_shared grid (bit-identical X)
export QWR_SUP_FORK=1             # overlap verify folds with MTP draft chain (bit-identical)
export QWR_V2F_ROT_DN=1          # fold GDN down-input rotation into v2f up epilogue (bit-identical)
export QWR_VA_TOPK_FAST=1         # exact parallel T=4 top-8 routing (bit-identical)
export QWR_VA_RESIDENT=1          # in-place MTP proposal bridge + mapped output copy + PLE overlap (bit-identical)

export QWR_D18_GDN=1            # tree-parallel GDN verify + 1-warp norm + capped contiguous tree fold (bit-identical)
export QWR_D18_MOE=1            # split T=4 up-verify gate/up warps across 16 warps (bit-identical)
export QWR_D18_GR=1             # paired GR dense-f16 down rows + lane-parallel epilogues (bit-identical; code default on)
# QWR_D18_GDN_FOLD=1 isolates capped contiguous tree fold when QWR_D18_GDN is unset; 0 forces full grid.
