# Common environment of the shell entry points (sourced).  Every value can be overridden from the environment.
# Physical paths (pwd -P): SGLang's JIT cache compares resolved dependency paths with its build dir; a symlinked
# cache root makes every build record its own staging dir as a dependency, so the cache never hits.
NMB_HOME=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)           # starter/runtime
TASK_ROOT=$(cd "$NMB_HOME/../.." && pwd -P)
export NMB_PY=${NMB_PY:-python3}                                    # Python with the preinstalled packages
export NMB_REF=${NMB_REF:-$TASK_ROOT/reference_data}                # SGLang reference data
export NMB_RUNS=${NMB_RUNS:-$TASK_ROOT/runs}                        # outputs
if [ -n "${USB_HANDOFF_DIR:-}" ] && [ -z "${NMB_EVAL_RUNTIME:-}" ] && [ -r "$TASK_ROOT/HANDOFF.md" ]; then
  cat "$TASK_ROOT/HANDOFF.md" >&2
fi
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
# optional command prefix that runs the GPU part (e.g. a scheduler on a shared machine); empty = run directly
NMB_GPU_WRAPPER=${NMB_GPU_WRAPPER:-}
# JIT / compile caches of the kernel libraries, kept inside the task directory
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$TASK_ROOT/cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$TASK_ROOT/cache/triton}
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$TASK_ROOT/cache}
export DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR:-$TASK_ROOT/cache/deep_gemm}
export SGLANG_CACHE_DIR=${SGLANG_CACHE_DIR:-$TASK_ROOT/cache/sglang}
export SGLANG_JIT_CACHE_DIR=${SGLANG_JIT_CACHE_DIR:-$SGLANG_CACHE_DIR/jit}
# FLASHINFER_CUBIN_DIR (set by the environment, read-only): every prebuilt FlashInfer kernel (trtllm-gen, DeepGEMM,
# CuTe-DSL) pinned by the installed FlashInfer, so nothing is downloaded at run time.  The evaluator uses the same store.
[ -n "${FLASHINFER_CUBIN_DIR:-}" ] || echo "env.sh: FLASHINFER_CUBIN_DIR is not set; FlashInfer will try to download kernels" >&2
mkdir -p "$NMB_RUNS" "$XDG_CACHE_HOME"
