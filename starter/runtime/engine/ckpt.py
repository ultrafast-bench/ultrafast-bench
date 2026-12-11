"""Checkpoint reader: TP-sharded slices of the raw DeepSeek-V4.1-Flash safetensors, read with
mmap'd slicing so a rank only touches the bytes it owns."""
from __future__ import annotations

import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

_DT = {
    "BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I8": torch.int8, "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu, "I64": torch.int64, "I32": torch.int32,
}


class Ckpt:
    def __init__(self, path: str):
        self.path = path
        self.cfg = json.load(open(os.path.join(path, "config.json")))
        self.text = self.cfg["text_config"]
        self.index = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self._hdr, self._mm = {}, {}
        self._lock = threading.Lock()
        self.used: set = set()  # every tensor name read (T5 weight coverage)

    def _file(self, fname):
        with self._lock:
            if fname not in self._hdr:
                fp = os.path.join(self.path, fname)
                with open(fp, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    self._hdr[fname] = (json.loads(fh.read(n)), 8 + n)
                self._mm[fname] = np.memmap(fp, dtype=np.uint8, mode="r")
            return self._hdr[fname], self._mm[fname]

    def has(self, name):
        return name in self.index

    def meta(self, name):
        (h, _), _ = self._file(self.index[name])
        m = h[name]
        return _DT[m["dtype"]], m["shape"]

    def read(self, name: str, dim: int | None = None, start: int = 0, stop: int | None = None) -> torch.Tensor:
        """Rows (dim=0) or columns (dim=1) [start, stop) of a tensor, as a CPU tensor."""
        fname = self.index[name]
        self.used.add(name)
        (h, base), mm = self._file(fname)
        m = h[name]
        dt, shape = _DT[m["dtype"]], m["shape"]
        esz = torch.empty((), dtype=dt).element_size()
        b0, _b1 = m["data_offsets"]
        raw = mm[base + b0: base + _b1]
        if dim is None or (start == 0 and (stop is None or stop == shape[dim])):
            arr = np.array(raw)
            return torch.from_numpy(arr).view(dt).view(*shape)
        stop = shape[dim] if stop is None else stop
        if dim == 0:
            row = int(np.prod(shape[1:])) * esz
            arr = np.array(raw[start * row: stop * row])
            return torch.from_numpy(arr).view(dt).view(stop - start, *shape[1:])
        assert dim == 1 and len(shape) == 2
        full = np.asarray(raw).reshape(shape[0], shape[1] * esz)
        arr = np.ascontiguousarray(full[:, start * esz: stop * esz])
        return torch.from_numpy(arr).view(dt).view(shape[0], stop - start)


def shard_range(n: int, rank: int, world: int):
    assert n % world == 0, (n, world)
    k = n // world
    return rank * k, (rank + 1) * k


def parallel_map(fn, items, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))
