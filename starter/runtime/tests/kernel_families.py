"""Report-only operator diagnostics: per-round counts of every compute-kernel family in the engine's round graph vs the
reference's draft + verify CUDA graphs (one round, rank 0).  Metadata / copy / collective-sync kernels are
not compared (the two runtimes organise those differently)."""
import collections
import json
import sys

FAMILIES = [
    ("mxfp8 dense GEMM", "dense_blockscaled_gemm"), ("mxfp8 quantize", "MXFP8Quantize"),
    ("fp4 MoE GEMM1", "bmm_MxE4m3_MxE2m1"), ("fp4 MoE GEMM2", "bmm_Bfloat16_MxE2m1"), ("MoE routing", "routingIndices"),
    ("router gate GEMM", "tiny_n_gemm_kernel"), ("router top-k", "_router_triton_kernel"), ("silu*mul clamp", "silu_mul_clamp"),
    ("MoE finalize+AR(+mHC)", "moe_finalize_all_reduce_kernel"), ("custom all-reduce", "all_reduce_1shot_push"),
    ("attention partial", "partial_gluon"), ("attention combine", "_combine"), ("fused wo_a", "wo_a_fused_kernel"),
    ("wo_a small batch", "_wo_a_partial"), ("SWA KV store", "fused_k_norm_rope_flashmla"),
    ("mHC stats", "_hc_mix_stats_partial_kernel"), ("mHC sinkhorn", "_hc_mix_reduce_sinkhorn_kernel"),
    ("mHC post", "_mhc_post_split_h_kernel"), ("hc combine+norm", "_hc_combine_norm"), ("hc combine", "_hc_combine_kernel"),
    ("rmsnorm+mxfp8", "_rmsnorm_mxfp8_kernel"), ("q rope store", "_q_rope_store"), ("rope", "deepseek_rope_kernel"),
    ("c2 compressor", "flash_c2_decode"), ("c1 compressor", "c1_decode"), ("index-K gemm", "n128k512"),
    ("index-K store", "index_k_kernel"), ("indexer head weights", "n32k5120"), ("indexer q", "index_q_kernel"),
    ("indexer logits", "sm100_paged_mqa_logits"), ("indexer top-k", "topk_small_batch"), ("engram hash", "_engram_hash_kernel"),
    ("engram gather", "_engram_gather_kernel"), ("engram gate", "_engram_gate_kernel"), ("rmsnorm", "RMSNormKernel"),
    ("vocab embedding", "_vocab_parallel_embedding_kernel"), ("sharded greedy", "_sharded_greedy"),
    ("vocab all-gather", ("nvlink_push_kernel", "_all_gather_kernel_inner")), ("cuBLAS", "nvjet"), ("cuBLAS split-K reduce", "splitKreduce"),
    ("row argmax", "_argmax_"), ("engram history commit", "_engram_commit_history"),
]


def families(names):
    c = collections.Counter()
    for n in names:
        for fam, key in FAMILIES:
            if any(k in n for k in (key if isinstance(key, tuple) else (key,))):
                c[fam] += 1
                break
    return c


def compare(audit_path, ref_path):
    mine = [n["name"] for n in json.load(open(audit_path))["order"]]
    ref = json.load(open(ref_path))
    a, b = families(mine), families(ref["draft"] + ref["verify"])
    # SGLang commits the engram history with the same kernel eagerly after the verify graph (host side); here it
    # is inside KT.  The verify-logits gather is SGLang's multimem all-gather vs a push all-gather here (both
    # exact copies), counted in one family.
    b["engram history commit"] += 1
    rows = {f: (a.get(f, 0), b.get(f, 0)) for f, _ in FAMILIES if a.get(f, 0) or b.get(f, 0)}
    diff = {f: v for f, v in rows.items() if v[0] != v[1]}
    return dict(per_family_engine_vs_ref=rows, mismatched=diff, equal=not diff)


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1))
