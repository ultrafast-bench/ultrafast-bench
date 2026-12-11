"""Runtime primitives: native lib loading, IPC static pool, TP all-reduce call sites, device-launched
round graph with block bookkeeping, and graph audit.  Nothing here allocates once the loop runs."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

_HERE = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(os.path.dirname(_HERE), "csrc")
CUDA_HOME = os.environ.get("CUDA_HOME", "/usr/local/cuda")
AR_MAX_BLOCKS = 64
MAX_RANKS = 8


def _build_lib() -> str:
    src = os.path.join(_CSRC, "nmb_rt.cu")
    h = hashlib.sha1(open(src, "rb").read()).hexdigest()[:12]
    out_dir = os.path.join(os.path.dirname(_HERE), "build")
    os.makedirs(out_dir, exist_ok=True)
    so = os.path.join(out_dir, f"libnmb_rt_{h}.so")
    if os.path.exists(so):
        return so
    tmp = so + f".tmp{os.getpid()}"
    obj = tmp + ".o"
    nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
    arch = os.environ.get("NMB_ARCH", "sm_103a")
    gen = f"-gencode=arch=compute_{arch[3:]},code={arch}"
    subprocess.check_call([nvcc, "-O3", "-std=c++17", "-rdc=true", "-Xcompiler", "-fPIC", gen, "-c", src, "-o", obj])
    subprocess.check_call([nvcc, "-shared", gen, "-rdc=true", obj, "-o", tmp, "-lcudadevrt", "-lcudart", "-L" + os.path.join(CUDA_HOME, "lib64", "stubs"), "-lcuda"])
    os.replace(tmp, so)
    os.remove(obj)
    return so


_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        L = ctypes.CDLL(_build_lib())
        u64, i32, i64 = ctypes.c_uint64, ctypes.c_int, ctypes.c_long
        L.nmb_allreduce.argtypes = [ctypes.POINTER(u64), ctypes.POINTER(u64), u64, i64, i32, i32, i32, i32, u64, i32, u64]
        L.nmb_tail_relaunch.argtypes = [u64, u64]
        L.nmb_stamp.argtypes = [u64, u64, i32, i32, i32, u64]
        L.nmb_graph_instantiate_device.argtypes = [u64, u64, ctypes.POINTER(u64)]
        L.nmb_graph_launch.argtypes = [u64, u64]
        L.nmb_error_string.restype = ctypes.c_char_p
        L.nmb_graph_audit.argtypes = [u64, ctypes.c_char_p, i64]
        L.nmb_capture_tail_node.argtypes = [u64, ctypes.POINTER(u64), ctypes.POINTER(i32)]
        _LIB = L
    return _LIB


def _check(e, what):
    if e != 0:
        raise RuntimeError(f"{what}: cuda error {e} {lib().nmb_error_string(e).decode()}")


def cur_stream() -> int:
    return torch.cuda.current_stream().cuda_stream


_DT = {torch.bfloat16: 0, torch.float32: 1}


@dataclass
class ArSite:
    """One all-reduce call site: the producer writes this rank's partial into `buf`; peers read it."""
    name: str
    buf: torch.Tensor
    peer_ptrs: list
    nbytes: int


class StaticPool:
    """All loop-visible memory is carved from here before capture.  The IPC part is peer-mapped."""

    def __init__(self, rank: int, world: int, ipc_bytes: int, group=None):
        self.rank, self.world = rank, world
        from torch._C._distributed_c10d import _SymmetricMemory
        group = group if group is not None else dist.group.WORLD
        dev = torch.device("cuda", torch.cuda.current_device())
        self.flag_bytes = AR_MAX_BLOCKS * MAX_RANKS * 8
        total = ipc_bytes + self.flag_bytes
        self._symm = _SymmetricMemory.empty_strided_p2p((total,), [1], torch.uint8, dev, group.group_name)
        self._sm = _SymmetricMemory.rendezvous(self._symm, group.group_name)
        self.peer_slabs = [self._sm.get_buffer(r, [total], torch.uint8) for r in range(world)]
        self.peer_slabs[rank].zero_()
        self.ipc = self.peer_slabs[rank][:ipc_bytes]
        self.flags = self.peer_slabs[rank][ipc_bytes:].view(torch.int64)
        self.epoch = torch.zeros(2, dtype=torch.int64, device="cuda")
        torch.cuda.synchronize()
        dist.barrier(group=group)
        self.ipc_base = [s.data_ptr() for s in self.peer_slabs]
        self.flag_base = [b + ipc_bytes for b in self.ipc_base]
        self.off = 0
        self.sites: dict[str, ArSite] = {}
        self.flag_ptrs = (ctypes.c_uint64 * MAX_RANKS)(*self.flag_base)

    def carve(self, nbytes: int) -> int:
        off = self.off
        self.off = (off + nbytes + 255) // 256 * 256
        if self.off > self.ipc.numel():
            raise MemoryError("static IPC pool exhausted")
        return off

    def ar_site(self, name: str, shape, dtype) -> ArSite:
        if name in self.sites:
            return self.sites[name]
        n = 1
        for d in shape:
            n *= d
        nbytes = n * torch.empty((), dtype=dtype).element_size()
        off = self.carve(nbytes)
        buf = self.ipc[off: off + nbytes].view(dtype).view(*shape)
        site = ArSite(name, buf, [b + off for b in self.ipc_base], nbytes)
        self.sites[name] = site
        return site

    def allreduce(self, site: ArSite, out: torch.Tensor, n: int | None = None, blocks: int = 16):
        """out <- sum over ranks (rank order, fp32 accumulate) of site.buf.  n = #elements (prefix)."""
        n = site.buf.numel() if n is None else n
        ptrs = (ctypes.c_uint64 * MAX_RANKS)(*site.peer_ptrs)
        _check(lib().nmb_allreduce(ptrs, self.flag_ptrs, out.data_ptr(), n, self.rank, self.world,
                                   _DT[site.buf.dtype], _DT[out.dtype], self.epoch.data_ptr(), blocks, cur_stream()),
               "allreduce")
        return out


@dataclass
class RoundGraph:
    """A captured round: linear chain of kernel nodes, block boundaries recorded during capture."""
    graph: torch.cuda.CUDAGraph
    exec_handle: int
    boundaries: list = field(default_factory=list)  # [(block_name, last_node_handle)]

    def launch(self):
        _check(lib().nmb_graph_launch(self.exec_handle, cur_stream()), "graph launch")

    def audit(self) -> dict:
        raw = self.graph.raw_cuda_graph()
        cap = 1 << 24
        buf = ctypes.create_string_buffer(cap)
        e = lib().nmb_graph_audit(raw, buf, cap)
        if e < 0:
            cap = -e + 16
            buf = ctypes.create_string_buffer(cap)
            e = lib().nmb_graph_audit(raw, buf, cap)
        _check(e, "audit")
        return json.loads(buf.value.decode())


class BlockRecorder:
    """Records the last captured node after each block, so every node maps to a fuse-plan block."""

    def __init__(self):
        self.boundaries = []

    def mark(self, block_name: str):
        node, cnt = ctypes.c_uint64(0), ctypes.c_int(0)
        _check(lib().nmb_capture_tail_node(cur_stream(), ctypes.byref(node), ctypes.byref(cnt)), "capture info")
        if cnt.value > 1:
            raise RuntimeError(f"capture is not a linear chain at end of block {block_name} ({cnt.value} deps)")
        self.boundaries.append((block_name, node.value))


def capture_round(fn, stream: torch.cuda.Stream, pool=None) -> RoundGraph:
    """fn(recorder) enqueues one full round (ending with the tail relaunch kernel)."""
    g = torch.cuda.CUDAGraph(keep_graph=True)
    rec = BlockRecorder()
    with torch.cuda.graph(g, pool=pool, stream=stream):
        fn(rec)
    ex = ctypes.c_uint64(0)
    with torch.cuda.stream(stream):
        _check(lib().nmb_graph_instantiate_device(g.raw_cuda_graph(), cur_stream(), ctypes.byref(ex)), "instantiate")
    return RoundGraph(g, ex.value, rec.boundaries)


def stamp(ctrl: torch.Tensor, stamps: torch.Tensor, col: int):
    _check(lib().nmb_stamp(ctrl.data_ptr(), stamps.data_ptr(), stamps.shape[0], col, stamps.shape[1], cur_stream()),
           "stamp")


def tail_relaunch(ctrl: torch.Tensor):
    _check(lib().nmb_tail_relaunch(ctrl.data_ptr(), cur_stream()), "tail relaunch")


def attribute_nodes(audit: dict, boundaries) -> list:
    """Walk the chain from its single root; assign each node to the block whose boundary closes it."""
    nodes = {n["handle"]: n for n in audit["nodes"]}
    succ, indeg = {h: [] for h in nodes}, {h: 0 for h in nodes}
    for a, b, _t in audit["edges"]:
        succ[a].append(b)
        indeg[b] += 1
    roots = [h for h in nodes if indeg[h] == 0]
    tails = [h for h in nodes if not succ[h]]
    order, frontier = [], list(roots)
    indeg2 = dict(indeg)
    while frontier:
        h = frontier.pop()
        order.append(h)
        for c in succ[h]:
            indeg2[c] -= 1
            if indeg2[c] == 0:
                frontier.append(c)
    bmap = {}
    for name, h in boundaries:
        if h and h not in bmap:
            bmap[h] = name
    out, cur_nodes = [], []
    for h in order:
        cur_nodes.append(h)
        if h in bmap:
            for x in cur_nodes:
                out.append(dict(nodes[x], block=bmap[h]))
            cur_nodes = []
    for x in cur_nodes:
        out.append(dict(nodes[x], block=None))
    return dict(order=out, roots=len(roots), tails=len(tails), n_nodes=len(nodes), n_edges=len(audit["edges"]))
