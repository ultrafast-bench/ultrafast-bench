"""Kernel shim: the SGLang v0.5.21 / FlashInfer / DeepGEMM kernel entry points the blocks call, with the
exact argument conventions SGLang uses for DeepSeek-V4.1 decode/verify (see notes/*).
Only kernel-level modules are imported here (sglang.kernels.*, flashinfer, deep_gemm, sgl_kernel);
nothing from SGLang's scheduler / model executor / speculative / memory-pool layers."""
from __future__ import annotations

import os

import torch

from . import isolate  # noqa: F401  (must precede sglang.kernels imports)
import flashinfer
from flashinfer import SfLayout
from flashinfer.autotuner import autotune
from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
from sgl_kernel import rmsnorm as _sgl_rmsnorm

from sglang.kernels.ops.embeddings.vocab_parallel_embedding import vocab_parallel_embedding
from sglang.kernels.ops.embeddings.engram_hash import engram_hash_ids, engram_commit_history, MODE_VERIFY
from sglang.kernels.ops.embeddings.engram_gather import engram_gather
from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn, hc_combine
from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm, hc_combine_norm_mxfp8
from sglang.kernels.ops.layernorm.mxfp8_epilogue import rmsnorm_mxfp8
from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
from sglang.kernels.ops.attention.dsv4.q_rope_store import q_rope_store
from sglang.kernels.ops.attention.dsv4.elementwise import fused_k_norm_rope_flashmla, fused_rope_inplace
from sglang.kernels.ops.attention.dsv4.decode_attention_sm100 import swapab_attention
from sglang.kernels.ops.attention.dsv4.wo_a import fused_rope_wo_a_bf16
from sglang.kernels.ops.attention.dsv4.low_ratio_compress import c1_decode_norm_rope_store, c2_decode_norm_rope_store
from sglang.kernels.ops.attention.dsv4.fp4_indexer_rope import index_k_norm_rope_pack_store, index_q_rope_pack_weights
from sglang.kernels.ops.attention.dsv4.index_logits import deep_gemm_fp4_paged_mqa_logits
from sglang.kernels.ops.attention.dsv4 import get_paged_mqa_logits_metadata, plan_topk_v2
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2
from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.gemm.small_gemm_bf16 import n128k512_gemm_bf16, n32k5120_gemm_bf16
from sglang.kernels.ops.gemm.dsv4_wo_a import wo_a_bf16_small_batch
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.moe.dsv4 import silu_and_mul_clamp
from sglang.kernels.ops.speculative.row_argmax import row_argmax
from sglang.kernels.ops.speculative.dspark.sharded_greedy import (_sharded_greedy_partial_kernel,
                                                                  _sharded_greedy_finish_kernel)
from sglang.kernels.ops.communication.all_reduce import (AllReduceAlgo, Communicator, PullPlane, PushPlane,
                                                         custom_all_reduce)
from sglang.kernels.ops.communication import all_reduce_fusion, nvlink_comm
from sglang.kernels.ops.communication.all_reduce_fusion import moe_finalize_all_reduce
from sglang.kernels.ops.communication.all_reduce_mhc import (all_reduce_mhc_norm, moe_finalize_all_reduce_mhc,
                                                             moe_finalize_all_reduce_mhc_quant)

EPS = 1e-20  # config rms_norm_eps
HC_EPS = 1e-6
SINKHORN = 20
SWIGLU = 10.0
IMAGE_TOKEN = 129264
V4 = "v4"


def rmsnorm(x, w, eps=EPS):
    return _sgl_rmsnorm(x, w, eps)


def mxfp8_quant_swz(x2d):
    return flashinfer.mxfp8_quantize(x2d, is_sf_swizzled_layout=True, alignment=32, backend="cute-dsl",
                                     sf_swizzle_layout=SfLayout.layout_128x4)


def mxfp8_linear(x, lin, xq=None, pin=True):
    """SGLang flashinfer_mxfp8_blockscaled_linear(backend='cute-dsl', pin_tactic=pin).  pin=False (target-model
    prefill rows >= 4096, as in SGLang) takes the tactic from flashinfer's AutoTuner cache (load_autotune_cache)."""
    x2d = x.view(-1, x.shape[-1]) if x is not None else None
    if xq is None:
        q, sf = mxfp8_quant_swz(x2d)
        rows = x2d.shape[0]
    else:
        q, sf = xq
        rows = q.shape[0]
    ws = lin.scale_swz
    ws_t = ws.t() if ws.ndim == 2 else ws
    if pin:
        with autotune(False, skip_ops={"mxfp8_gemm"}):
            out = flashinfer.mm_mxfp8(q, lin.weight.t(), sf, ws_t, out_dtype=torch.bfloat16,
                                      use_8x4_sf_layout=False, backend="cute-dsl")
    else:
        out = flashinfer.mm_mxfp8(q, lin.weight.t(), sf, ws_t, out_dtype=torch.bfloat16,
                                  use_8x4_sf_layout=False, backend="cute-dsl")
    return out.view(rows, lin.weight.shape[0])


# SGLang's FlashInfer autotune results for this deployment (its startup autotune writes
# <cache dir>/flashinfer/autotune/<flashinfer>/<arch>/<model key>/rank_tp{r}_pp0_dp0.json; target, then draft);
# shipped with the reference data: $NMB_REF/autotune/{target,draft}/
from .paths import AUTOTUNE_CACHES  # noqa: E402


def load_autotune_cache(rank):
    """Load SGLang's tuned tactics into flashinfer's AutoTuner (what an SGLang worker holds after start-up)."""
    from flashinfer.autotuner import AutoTuner
    loaded = []
    for d in AUTOTUNE_CACHES.split(","):
        p = os.path.join(os.path.expanduser(d.strip()), f"rank_tp{rank}_pp0_dp0.json")
        if os.path.isfile(p) and AutoTuner.get().load_configs(p):
            loaded.append(p)
    if not loaded and os.environ.get("NMB_ALLOW_NO_AUTOTUNE_CACHE") != "1":
        raise RuntimeError(f"SGLang's FlashInfer autotune cache not found ({AUTOTUNE_CACHES}); prefill chunks of >= 4096 "
                           "rows would use other GEMM tactics than SGLang. Set NMB_FI_AUTOTUNE_CACHES or "
                           "NMB_ALLOW_NO_AUTOTUNE_CACHE=1.")
    return loaded


def routed_quant(x):
    xq, xs = flashinfer.mxfp8_quantize(x, False, alignment=x.shape[-1], backend="cute-dsl",
                                       sf_swizzle_layout=SfLayout.layout_linear)
    return xq, xs.view(torch.float8_e4m3fn).reshape(x.shape[0], -1)


class Comms:
    """The two push planes SGLang uses at TP=4: the generic CA-v2 plane (embedding / engram / draft
    all-reduces, vocab gathers) and the push-only fused plane (all_reduce_mhc_*, moe_finalize_*).
    Both live in torch symmetric memory, like SGLang's CustomAllReduceV2."""

    def __init__(self, rank, world, group):
        from torch._C._distributed_c10d import _SymmetricMemory
        import torch.distributed as dist
        dev = torch.device("cuda", torch.cuda.current_device())
        self.rank, self.world = rank, world

        def plane(slot_bytes, nblocks, pull_bytes=0, pull_blocks=0):
            # SGLang CustomAllReduceV2 layout per rank: [2*world push slots | pull buffer | pull semaphores]
            push_bytes = 2 * world * slot_bytes
            sem_bytes = 128 * pull_blocks
            total = push_bytes + pull_bytes + sem_bytes
            t = _SymmetricMemory.empty_strided_p2p((total,), [1], torch.uint8, dev, group.group_name)
            sm = _SymmetricMemory.rendezvous(t, group.group_name)
            slabs = [sm.get_buffer(i, [total], torch.uint8) for i in range(world)]
            slabs[rank].zero_()
            torch.cuda.synchronize()
            dist.barrier(group=group)
            counter = torch.zeros((nblocks,), dtype=torch.uint32, device=dev)
            push = PushPlane(rank, world, workspaces=[s[:push_bytes].view(2 * world, slot_bytes) for s in slabs],
                             counter=counter.view(-1, 1).view(torch.uint8), mc_workspace=None)
            pull = None
            if pull_bytes:
                pull = PullPlane(rank, world, workspaces=[s[push_bytes:push_bytes + pull_bytes] for s in slabs],
                                 semaphores=[s[push_bytes + pull_bytes:total].view(pull_blocks, 128) for s in slabs],
                                 mc_workspace=None, mc_semaphore=None)
            return dict(tensor=t, symm=sm, slabs=slabs, counter=counter, comm=Communicator(push=push, pull=pull))

        nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        # generic CA-v2 plane (world 4, SM100 eager config): push 3 MiB, pull 16 MiB (clipped by
        # SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB), 96 pull blocks, no multicast at world 4
        self.ca = plane(3 * 1024 * 1024, nsm, pull_bytes=16 * 1024 * 1024, pull_blocks=96)
        self.fused = plane(4 * 1024 * 1024, 512)
        all_reduce_fusion.register_comm(self.fused["comm"])
        dist.barrier(group=group)
        self.nccl = None  # NCCL group for prefill all-reduces > 16 MiB (created lazily, never used in the loop)

    def all_reduce(self, x):
        return custom_all_reduce(self.ca["comm"], x, AllReduceAlgo.ONE_SHOT_PUSH, graph_params=None,
                                 use_multicast=False)

    PUSH_MAX, PULL_MAX = 3 * 1024 * 1024, 16 * 1024 * 1024

    def all_reduce_any(self, x):
        """SGLang GroupCoordinator.all_reduce outside capture: CA-v2 1shot push <= 3 MiB, 2shot pull <= 16 MiB,
        else NCCL (torch.distributed, in place).  Used by the eager prefill only."""
        nbytes = x.numel() * x.element_size()
        if nbytes <= self.PUSH_MAX:
            return self.all_reduce(x)
        if nbytes <= self.PULL_MAX:
            return custom_all_reduce(self.ca["comm"], x, AllReduceAlgo.TWO_SHOT_PULL, graph_params=None,
                                     use_multicast=False)
        import torch.distributed as dist
        if self.nccl is None:
            import os
            # SGLang's defaults for this deployment (entrypoints/engine.py): cuMem and NVLS off, NCCL picks the
            # algorithm / protocol / channels itself
            for k_, v_ in (("NCCL_CUMEM_ENABLE", "0"), ("NCCL_NVLS_ENABLE", "0")):
                os.environ.setdefault(k_, v_)
            self.nccl = dist.new_group(backend="nccl")
            if self.rank == 0:
                print("[nmb] prefill NCCL config:", {k_: os.environ.get(k_) for k_ in
                      ("NCCL_ALGO", "NCCL_PROTO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS", "NCCL_NVLS_ENABLE",
                       "NCCL_CUMEM_ENABLE")},
                      flush=True)
        dist.all_reduce(x, group=self.nccl)
        return x

    def gather_stacked(self, local):
        rows, width = local.shape
        out = torch.empty((self.world * rows, width), dtype=local.dtype, device=local.device)
        nvlink_comm.all_gather_push(self.ca["comm"], local, out)
        return out
