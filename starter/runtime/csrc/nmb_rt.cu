// nmb_rt: runtime primitives of the decode engine.
//   * one-shot TP all-reduce over CUDA-IPC peer buffers (fixed rank-order fp32 sum, so every
//     rank gets bit-identical results); epoch counter lives in device memory -> graph replayable
//   * device-side self relaunch of the round graph (cudaStreamGraphTailLaunch)
//   * graph instantiate-for-device-launch / upload / launch, and a node/edge audit
// Exposed as plain C functions (loaded with ctypes); all pointers are passed as integers.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define NMB_MAX_RANKS 8
#define NMB_AR_MAX_BLOCKS 64

struct ArPeers {
  void* data[NMB_MAX_RANKS];             // peer-mapped data buffers (this call site)
  unsigned long long* flags[NMB_MAX_RANKS];  // peer-mapped flag arrays [NMB_AR_MAX_BLOCKS][NMB_MAX_RANKS]
};

__device__ __forceinline__ void st_release_sys(unsigned long long* p, unsigned long long v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acquire_sys(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

// in-place-capable: out may alias this rank's data buffer only if reads finished; we never alias.
// T = element type of the data buffers (bf16 or fp32); OutT = output type.
template <typename T, typename OutT>
__global__ void nmb_allreduce_kernel(ArPeers peers, OutT* __restrict__ out, long n, int rank, int world,
                                     unsigned long long* __restrict__ epoch_ctr) {
  // epoch: every rank executes the same sequence of all-reduces, so the local counter agrees.
  __shared__ unsigned long long epoch;
  if (threadIdx.x == 0) epoch = *((volatile unsigned long long*)epoch_ctr) + 1;
  __syncthreads();
  // start barrier, one per block: tell every peer that my data is ready, wait for theirs.
  if (threadIdx.x < world) {
    int p = threadIdx.x;
    __threadfence_system();
    st_release_sys(peers.flags[p] + blockIdx.x * NMB_MAX_RANKS + rank, epoch);
    const unsigned long long* mine = peers.flags[rank] + blockIdx.x * NMB_MAX_RANKS + p;
    while (ld_acquire_sys(mine) < epoch) {
    }
  }
  __syncthreads();
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < NMB_MAX_RANKS; ++r) {
      if (r < world) {
        const T* src = (const T*)peers.data[r];
        float v;
        if constexpr (sizeof(T) == 2) v = __bfloat162float(src[i]); else v = (float)src[i];
        acc = (r == 0) ? v : acc + v;
      }
    }
    if constexpr (sizeof(OutT) == 2) out[i] = __float2bfloat16(acc); else out[i] = acc;
  }
  // epoch bump by the last block to finish: every block has read the counter before arriving here.
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    unsigned long long prev = atomicAdd(epoch_ctr + 1, 1ull);
    if (prev == gridDim.x - 1) {
      epoch_ctr[1] = 0;
      *((volatile unsigned long long*)epoch_ctr) = epoch;
      __threadfence();
    }
  }
}

extern "C" {

// dtype codes: 0 = bf16, 1 = fp32
int nmb_allreduce(const uint64_t* data_ptrs, const uint64_t* flag_ptrs, uint64_t out, long n, int rank,
                  int world, int in_dtype, int out_dtype, uint64_t epoch_ctr, int blocks, uint64_t stream) {
  ArPeers p;
  memset(&p, 0, sizeof(p));
  for (int r = 0; r < world; ++r) {
    p.data[r] = (void*)data_ptrs[r];
    p.flags[r] = (unsigned long long*)flag_ptrs[r];
  }
  if (blocks > NMB_AR_MAX_BLOCKS) blocks = NMB_AR_MAX_BLOCKS;
  cudaStream_t s = (cudaStream_t)stream;
  if (in_dtype == 0 && out_dtype == 0)
    nmb_allreduce_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 512, 0, s>>>(p, (__nv_bfloat16*)out, n, rank, world, (unsigned long long*)epoch_ctr);
  else if (in_dtype == 0 && out_dtype == 1)
    nmb_allreduce_kernel<__nv_bfloat16, float><<<blocks, 512, 0, s>>>(p, (float*)out, n, rank, world, (unsigned long long*)epoch_ctr);
  else if (in_dtype == 1 && out_dtype == 1)
    nmb_allreduce_kernel<float, float><<<blocks, 512, 0, s>>>(p, (float*)out, n, rank, world, (unsigned long long*)epoch_ctr);
  else if (in_dtype == 1 && out_dtype == 0)
    nmb_allreduce_kernel<float, __nv_bfloat16><<<blocks, 512, 0, s>>>(p, (__nv_bfloat16*)out, n, rank, world, (unsigned long long*)epoch_ctr);
  else
    return -1;
  return (int)cudaGetLastError();
}

}  // extern "C"

// ---------------------------------------------------------------------------------------------
// Device-driven loop control.  ctrl layout (int64 words):
//   [0] round      rounds completed (incremented by the commit/KT block before this kernel)
//   [1] max_rounds stop after this many rounds
//   [2] stop       set by KT when the token budget is reached
//   [3] launches   number of successful tail launches
//   [4] launch_err last cudaGraphLaunch error code (0 ok)
__global__ void nmb_tail_relaunch_kernel(long long* ctrl) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  volatile long long* c = ctrl;
  if (c[2] != 0 || c[0] >= c[1]) return;
  cudaGraphExec_t self = cudaGetCurrentGraphExec();
  cudaError_t e = (self == nullptr) ? cudaErrorInvalidValue : cudaGraphLaunch(self, cudaStreamGraphTailLaunch);
  if (e == cudaSuccess) c[3] = c[3] + 1; else { c[4] = (long long)e; c[2] = 2; }
}

// Per-round device timestamp (globaltimer ns) at row min(ctrl[0], cap-1), column col.
__global__ void nmb_stamp_kernel(const long long* ctrl, unsigned long long* stamps, int cap, int col, int ncol) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  long long r = ctrl[0];
  if (r > cap - 1) r = cap - 1;
  stamps[r * ncol + col] = t;
}

extern "C" {

int nmb_stamp(uint64_t ctrl, uint64_t stamps, int cap, int col, int ncol, uint64_t stream) {
  nmb_stamp_kernel<<<1, 32, 0, (cudaStream_t)stream>>>((const long long*)ctrl, (unsigned long long*)stamps, cap, col, ncol);
  return (int)cudaGetLastError();
}

int nmb_tail_relaunch(uint64_t ctrl, uint64_t stream) {
  nmb_tail_relaunch_kernel<<<1, 32, 0, (cudaStream_t)stream>>>((long long*)ctrl);
  return (int)cudaGetLastError();
}

// Instantiate a captured graph for device launch and upload it.
int nmb_graph_instantiate_device(uint64_t graph, uint64_t stream, uint64_t* exec_out) {
  cudaGraphExec_t exec = nullptr;
  cudaError_t e = cudaGraphInstantiateWithFlags(&exec, (cudaGraph_t)graph, cudaGraphInstantiateFlagDeviceLaunch);
  if (e != cudaSuccess) return (int)e;
  e = cudaGraphUpload(exec, (cudaStream_t)stream);
  if (e != cudaSuccess) return (int)e;
  *exec_out = (uint64_t)exec;
  return 0;
}

int nmb_graph_launch(uint64_t exec, uint64_t stream) {
  return (int)cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream);
}

const char* nmb_error_string(int e) { return cudaGetErrorString((cudaError_t)e); }

// Audit: writes a JSON description of the graph into buf.
// {"nodes":[{"id":i,"type":t,"name":"kernel"}...],"edges":[[a,b,type],...]}
int nmb_graph_audit(uint64_t graph, char* buf, long buflen) {
  cudaGraph_t g = (cudaGraph_t)graph;
  size_t n = 0;
  cudaError_t e = cudaGraphGetNodes(g, nullptr, &n);
  if (e != cudaSuccess) return (int)e;
  std::vector<cudaGraphNode_t> nodes(n);
  e = cudaGraphGetNodes(g, nodes.data(), &n);
  if (e != cudaSuccess) return (int)e;
  std::string s = "{\"nodes\":[";
  for (size_t i = 0; i < n; ++i) {
    cudaGraphNodeType t;
    cudaGraphNodeGetType(nodes[i], &t);
    const char* name = "";
    if (t == cudaGraphNodeTypeKernel) {
      // driver-level query works for runtime-launched and module (Triton / CuTe / cubin) kernels alike
      CUDA_KERNEL_NODE_PARAMS dp;
      memset(&dp, 0, sizeof(dp));
      name = "?";
      if (cuGraphKernelNodeGetParams((CUgraphNode)nodes[i], &dp) == CUDA_SUCCESS) {
        const char* nm = nullptr;
        if (dp.func != nullptr && cuFuncGetName(&nm, dp.func) == CUDA_SUCCESS && nm) name = nm;
        else if (dp.kern != nullptr && cuKernelGetName(&nm, dp.kern) == CUDA_SUCCESS && nm) name = nm;
      }
      if (name[0] == '?') {
        cudaKernelNodeParams kp;
        memset(&kp, 0, sizeof(kp));
        if (cudaGraphKernelNodeGetParams(nodes[i], &kp) == cudaSuccess && kp.func != nullptr) {
          const char* nm = nullptr;
          if (cudaFuncGetName(&nm, kp.func) == cudaSuccess && nm) name = nm;
        }
        cudaGetLastError();
      }
    }
    char tmp[64];
    snprintf(tmp, sizeof(tmp), "%s{\"id\":%zu,\"type\":%d,\"handle\":%llu,\"name\":\"", i ? "," : "", i, (int)t,
             (unsigned long long)(uintptr_t)nodes[i]);
    s += tmp;
    for (const char* c = name; *c; ++c) {
      if (*c == '"' || *c == '\\') s += '\\';
      s += *c;
    }
    s += "\"}";
  }
  s += "],\"edges\":[";
  size_t ne = 0;
  e = cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &ne);
  if (e != cudaSuccess) return (int)e;
  std::vector<cudaGraphNode_t> from(ne), to(ne);
  std::vector<cudaGraphEdgeData> ed(ne);
  e = cudaGraphGetEdges(g, from.data(), to.data(), ed.data(), &ne);
  if (e != cudaSuccess) return (int)e;
  for (size_t i = 0; i < ne; ++i) {
    char tmp[96];
    snprintf(tmp, sizeof(tmp), "%s[%llu,%llu,%d]", i ? "," : "", (unsigned long long)(uintptr_t)from[i],
             (unsigned long long)(uintptr_t)to[i], (int)ed[i].type);
    s += tmp;
  }
  s += "]}";
  if ((long)s.size() + 1 > buflen) return -(int)(s.size() + 1);
  memcpy(buf, s.c_str(), s.size() + 1);
  return 0;
}

// The node most recently added to a capturing stream (for block-boundary bookkeeping).
int nmb_capture_tail_node(uint64_t stream, uint64_t* node_out, int* count_out) {
  cudaStreamCaptureStatus st;
  const cudaGraphNode_t* deps = nullptr;
  size_t ndeps = 0;
  cudaGraph_t g = nullptr;
  cudaError_t e = cudaStreamGetCaptureInfo((cudaStream_t)stream, &st, nullptr, &g, &deps, nullptr, &ndeps);
  if (e != cudaSuccess) return (int)e;
  *count_out = (int)ndeps;
  *node_out = ndeps ? (uint64_t)(uintptr_t)deps[0] : 0;
  return 0;
}

}  // extern "C"
